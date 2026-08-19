# -------------------------------------------------------------------------------------------------
# Trains an LSTM-based variational audio autoencoder on short Vocos feature representations: 
# it encodes 48 kHz waveform excerpts into Vocos mel spectra, 
# compresses them into latent vectors with a recurrent encoder/decoder, 
# reconstructs and decodes them back to audio, and optimizes mel MSE, 
# perceptually weighted multi-resolution STFT, and cyclic KL-divergence losses. 
# -------------------------------------------------------------------------------------------------

# -------------------------------------------------------------------------------------------------
# Imports
# -------------------------------------------------------------------------------------------------

import os, time
import json
import csv
import numpy as np
import random
import glob

import torch
from torch import nn
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from collections import OrderedDict
from matplotlib import pyplot as plt
from sklearn.manifold import TSNE

import torchaudio
import simpleaudio as sa
from vocos import Vocos

import auraloss

# -------------------------------------------------------------------------------------------------
# Compute Unit
# -------------------------------------------------------------------------------------------------

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('Using {} device'.format(device))

# -------------------------------------------------------------------------------------------------
# Audio Settings
# -------------------------------------------------------------------------------------------------

audio_file_path = "E:/data/audio/Gutenberg/"
audio_files = ["Night_and_Day_by_Virginia_Woolf_48khz.wav"]

audio_sample_rate = 48000 # numer of audio samples per sec
audio_channels = 1

audio_window_length_vocos = 29696 # 117 mel frames worth of audio
audio_window_length_vae = 2048 # 9 mel frames worth of audio
audio_mel_count_vocos = None # will be calculated
audio_mel_count_vae = None
audio_window_offset = 960

# -------------------------------------------------------------------------------------------------
# Save Paths Settings
# -------------------------------------------------------------------------------------------------

save_path = "results/"
save_weights_path = os.path.join(save_path, "weights/")
save_history_path = os.path.join(save_path, "histories/")
save_audio_path = os.path.join(save_path, "audio/")

os.makedirs(save_weights_path, exist_ok=True)
os.makedirs(save_history_path, exist_ok=True)
os.makedirs(save_audio_path, exist_ok=True)

# -------------------------------------------------------------------------------------------------
# Model Settings
# -------------------------------------------------------------------------------------------------

latent_dim = 32
ae_rnn_layer_count = 2
ae_rnn_layer_size = 512
ae_dense_layer_sizes = [ 512 ]

# -------------------------------------------------------------------------------------------------
# Training Settings
# -------------------------------------------------------------------------------------------------

data_count = 100000 # 100000
batch_size = 128
epochs = 400

ae_learning_rate = 1e-4
ae_rec_loss_scale = 5.0

ae_beta = 0.0 # will be calculated
ae_beta_cycle_duration = 100
ae_beta_min_const_duration = 20
ae_beta_max_const_duration = 20
ae_min_beta = 0.0
ae_max_beta = 0.1

save_history = True
save_weights = True
load_weights = False
model_save_interval = 50
encoder_weights_file = "results/weights/encoder_weights_epoch_400"
decoder_weights_file = "results/weights/decoder_weights_epoch_400"

# -------------------------------------------------------------------------------------------------
# Fix Seeds
# -------------------------------------------------------------------------------------------------

def set_all_seeds(seed: int):
    # Python's built-in RNG
    random.seed(seed)
    # NumPy RNG
    np.random.seed(seed)
    # PyTorch RNG (CPU)
    torch.manual_seed(seed)
    # PyTorch RNG (CUDA)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # for multi-GPU
    # (optional) PyTorch backend for deterministic behavior
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_all_seeds(42)

# -------------------------------------------------------------------------------------------------
# Load Vocoder Model
# -------------------------------------------------------------------------------------------------

vocos = Vocos.from_pretrained("kittn/vocos-mel-48khz-alpha1").to(device)

# freeze model parameters
for param in vocos.parameters():
    param.requires_grad = False

# determine number of mel spectra procuced by waveform of length audio_window_length_vocos
vocoder_features = vocos.feature_extractor(torch.rand(size=(1, audio_window_length_vocos), dtype=torch.float32).to(device))
audio_mel_count_vocos = vocoder_features.shape[-1]
audio_mel_filter_count = vocoder_features.shape[1]

print("audio_mel_count_vocos ", audio_mel_count_vocos, " audio_mel_filter_count ", audio_mel_filter_count)

# assert that the waveform length for vocos feature extraction is the same as the waveform length after vocos decodes the features
assert vocos.decode(vocoder_features).shape[-1] == audio_window_length_vocos, "the length of the waveform that vocos encodes into mels and decodes from mels must be identical"

# determine number of mel spectra procuced by waveform of length audio_window_length_vae

vocoder_features = vocos.feature_extractor(torch.rand(size=(1, audio_window_length_vae), dtype=torch.float32).to(device))
audio_mel_count_vae = vocoder_features.shape[-1]
audio_mel_filter_count = vocoder_features.shape[1]

print("audio_mel_count_vae ", audio_mel_count_vae, " audio_mel_filter_count ", audio_mel_filter_count)

#assert that the number of mels spectra produced by Vocos is an integer multiple of the number of mels consumed by the vae
assert audio_mel_count_vocos % audio_mel_count_vae == 0, "vocos mel count must be an integer multiple of vae mel count "

audio_vae_mels_per_vocos_mels = audio_mel_count_vocos // audio_mel_count_vae

# assert that the waveform length for vocos feature extraction is the same as the waveform length after vocos decodes the features
assert vocos.decode(vocoder_features).shape[-1] == audio_window_length_vae, "the length of the waveform that vocos encodes into mels and decodes from mels must be identical"

# -------------------------------------------------------------------------------------------------
# Create Dataset
# -------------------------------------------------------------------------------------------------

class AudioDataset(Dataset):
    def __init__(self, audio_file_path, audio_files, audio_window_length_vocos, audio_data_count):
        self.audio_file_path = audio_file_path
        self.audio_files = audio_files
        self.audio_window_length_vocos = audio_window_length_vocos
        self.audio_data_count = audio_data_count
        
        self.audio_waveforms = []
        
        for audio_file in self.audio_files:
            audio_waveform, _ = torchaudio.load(self.audio_file_path + "/" + audio_file)
            self.audio_waveforms.append(audio_waveform)
    
    def __len__(self):
        return self.audio_data_count
    
    def __getitem__(self, idx):
        
        audio_index = torch.randint(0, len(self.audio_waveforms), size=(1,))
        audio_waveform = self.audio_waveforms[audio_index]
        
        audio_length = audio_waveform.shape[1]
        audio_excerpt_start = torch.randint(0, audio_length - self.audio_window_length_vocos, size=(1,))
        audio_excerpt = audio_waveform[:, audio_excerpt_start:audio_excerpt_start+self.audio_window_length_vocos]
        audio_excerpt = audio_excerpt[0]
        
        return audio_excerpt

full_dataset = AudioDataset(audio_file_path, audio_files, audio_window_length_vocos, data_count)
dataset_size = len(full_dataset)

data_item = full_dataset[0]

print("data_item s ", data_item.shape)

dataloader = DataLoader(full_dataset, batch_size=batch_size, shuffle=True)

batch_x = next(iter(dataloader))

print("batch_x s ", batch_x.shape)

# test converion of audio waveform into vocos mel spectra

audio_batch = next(iter(dataloader)).to(device)
audio_batch_mels = vocos.feature_extractor(audio_batch.unsqueeze(1))

print("audio_batch s ", audio_batch.shape)
print("audio_batch_mels s ", audio_batch_mels.shape)

# -------------------------------------------------------------------------------------------------
# Create Models
# -------------------------------------------------------------------------------------------------

# create encoder model

class Encoder(nn.Module):
    def __init__(self, sequence_length, mel_filter_count, latent_dim, rnn_layer_count, rnn_layer_size, dense_layer_sizes):
        super(Encoder, self).__init__()
        
        self.sequence_length = sequence_length
        self.mel_filter_count = mel_filter_count
        self.latent_dim = latent_dim
        self.rnn_layer_count = rnn_layer_count
        self.rnn_layer_size = rnn_layer_size 
        self.dense_layer_sizes = dense_layer_sizes
    
        # create recurrent layers
        rnn_layers = []
        rnn_layers.append(("encoder_rnn_0", nn.LSTM(self.mel_filter_count, self.rnn_layer_size, self.rnn_layer_count, batch_first=True)))
        
        self.rnn_layers = nn.Sequential(OrderedDict(rnn_layers))
        
        # create dense layers
        
        dense_layers = []
        
        dense_layers.append(("encoder_dense_0", nn.Linear(self.rnn_layer_size, self.dense_layer_sizes[0])))
        dense_layers.append(("encoder_dense_relu_0", nn.ReLU()))
        
        dense_layer_count = len(self.dense_layer_sizes)
        for layer_index in range(1, dense_layer_count):
            dense_layers.append(("encoder_dense_{}".format(layer_index), nn.Linear(self.dense_layer_sizes[layer_index-1], self.dense_layer_sizes[layer_index])))
            dense_layers.append(("encoder_dense_relu_{}".format(layer_index), nn.ReLU()))
            
        self.dense_layers = nn.Sequential(OrderedDict(dense_layers))
        
        # create final dense layers
            
        self.fc_mu = nn.Linear(self.dense_layer_sizes[-1], self.latent_dim)
        self.fc_std = nn.Linear(self.dense_layer_sizes[-1], self.latent_dim)
        
    def forward(self, x):
        
        x, (_, _) = self.rnn_layers(x)
        
        x = x[:, -1, :] # only last time step 
        
        x = self.dense_layers(x)
        
        mu = self.fc_mu(x)
        std = self.fc_std(x)
    
        return mu, std

    def reparameterize(self, mu, std):
        z = mu + std*torch.randn_like(std)
        return z
    
encoder = Encoder(audio_mel_count_vae, audio_mel_filter_count, latent_dim, ae_rnn_layer_count, ae_rnn_layer_size, ae_dense_layer_sizes).to(device)

print(encoder)

if load_weights and encoder_weights_file:
    encoder.load_state_dict(torch.load(encoder_weights_file, map_location=device))

# test encoder
audio_batch = next(iter(dataloader)).to(device)
audio_batch_mels = vocos.feature_extractor(audio_batch.unsqueeze(1))
audio_encoder_in = audio_batch_mels[:, :, :, -audio_mel_count_vae:].squeeze(1).permute((0, 2, 1))
audio_encoder_out_mu, audio_encoder_out_std = encoder(audio_encoder_in)
audio_encoder_out = encoder.reparameterize(audio_encoder_out_mu, audio_encoder_out_std)

print("audio_batch s ", audio_batch.shape)
print("audio_batch_mels s ", audio_batch_mels.shape)
print("audio_encoder_in s ", audio_encoder_in.shape)
print("audio_encoder_out_mu s ", audio_encoder_out_mu.shape)
print("audio_encoder_out_std s ", audio_encoder_out_std.shape)
print("audio_encoder_out s ", audio_encoder_out.shape)

# Decoder 
class Decoder(nn.Module):
    def __init__(self, sequence_length, mel_filter_count, latent_dim, rnn_layer_count, rnn_layer_size, dense_layer_sizes):
        super(Decoder, self).__init__()
        
        self.sequence_length = sequence_length
        self.mel_filter_count = mel_filter_count
        self.latent_dim = latent_dim
        self.rnn_layer_size = rnn_layer_size
        self.rnn_layer_count = rnn_layer_count
        self.dense_layer_sizes = dense_layer_sizes

        # create dense layers
        dense_layers = []
        
        dense_layers.append(("decoder_dense_0", nn.Linear(latent_dim, self.dense_layer_sizes[0])))
        dense_layers.append(("decoder_relu_0", nn.ReLU()))

        dense_layer_count = len(self.dense_layer_sizes)
        for layer_index in range(1, dense_layer_count):
            dense_layers.append(("decoder_dense_{}".format(layer_index), nn.Linear(self.dense_layer_sizes[layer_index-1], self.dense_layer_sizes[layer_index])))
            dense_layers.append(("decoder_dense_relu_{}".format(layer_index), nn.ReLU()))
 
        self.dense_layers = nn.Sequential(OrderedDict(dense_layers))
        
        # create rnn layers
        rnn_layers = []

        rnn_layers.append(("decoder_rnn_0", nn.LSTM(self.dense_layer_sizes[-1], self.rnn_layer_size, self.rnn_layer_count, batch_first=True)))
        
        self.rnn_layers = nn.Sequential(OrderedDict(rnn_layers))
        
        # final output dense layer
        final_layers = []
        
        final_layers.append(("decoder_dense_{}".format(dense_layer_count), nn.Linear(self.rnn_layer_size, self.mel_filter_count)))
        
        self.final_layers = nn.Sequential(OrderedDict(final_layers))
        
    def forward(self, x):
        
        # dense layers
        x = self.dense_layers(x)
        
        # repeat vector
        x = torch.unsqueeze(x, dim=1)
        x = x.repeat(1, self.sequence_length, 1)
        
        # rnn layers
        x, (_, _) = self.rnn_layers(x)
        
        # final time distributed dense layer
        x_reshaped = x.contiguous().view(-1, self.rnn_layer_size)  # (batch_size * sequence, input_size)
        
        yhat = self.final_layers(x_reshaped)
        
        yhat = yhat.contiguous().view(-1, self.sequence_length, self.mel_filter_count)

        return yhat

ae_dense_layer_sizes_reversed = ae_dense_layer_sizes.copy()
ae_dense_layer_sizes_reversed.reverse()

decoder = Decoder(audio_mel_count_vae, audio_mel_filter_count, latent_dim, ae_rnn_layer_count, ae_rnn_layer_size, ae_dense_layer_sizes_reversed).to(device)

print(decoder)

if load_weights and decoder_weights_file:
    decoder.load_state_dict(torch.load(decoder_weights_file, map_location=device))

# test decoder
audio_decoder_in = audio_encoder_out
audio_decoder_out = decoder(audio_decoder_in)
audio_features = torch.cat([audio_batch_mels[:, 0, :, :-audio_mel_count_vae], audio_decoder_out.permute(0, 2, 1)], dim=2)
audio_batch = vocos.decode(audio_features)

print("audio_decoder_in s ", audio_decoder_in.shape)
print("audio_decoder_out s ", audio_decoder_out.shape)
print("audio_features s ", audio_features.shape)
print("audio_batch s ", audio_batch.shape)

# -------------------------------------------------------------------------------------------------
# Losses
# -------------------------------------------------------------------------------------------------

mse_loss = nn.MSELoss()
cross_entropy = nn.BCELoss()

# KL Divergence

def variational_loss(mu, std):
    #returns the varialtional loss from arguments mean and standard deviation std
    #see also: see Appendix B from VAE paper:
    # Kingma and Welling. Auto-Encoding Variational Bayes. ICLR, 2014
    #https://arxiv.org/abs/1312.6114
    vl=-0.5*torch.mean(1+ 2*torch.log(std)-mu.pow(2) -(std.pow(2)))
    return vl
   
def variational_loss2(mu, std):
    #returns the varialtional loss from arguments mean and standard deviation std
    #alternative: mean squared distance from ideal mu=0 and std=1:
    vl=torch.mean(mu.pow(2)+(1-std).pow(2))
    return vl

# Define perceptial loss: MR-STFT with perceptual mel weighting
perc_loss = auraloss.freq.MultiResolutionSTFTLoss(
    fft_sizes=[1024, 2048, 8192],
    hop_sizes=[256, 512, 2048],
    win_lengths=[1024, 2048, 8192],
    scale="mel",          # use mel-scaled spectrograms
    n_bins=128,           # number of mel bins for the perceptual weighting
    sample_rate=48000,    # set to the actual SR used (48 kHz in your code)
    perceptual_weighting=True
)

def ae_mel_loss(y_mels, yhat_mels):
    
    _aml = mse_loss(yhat_mels, y_mels)

    return _aml

def ae_perc_loss(y_wave, yhat_wave):
    
    apl = perc_loss(yhat_wave, y_wave)
    
    return apl

def ae_loss(y_wave, yhat_wave, y_mels, yhat_mels, mu, std):

    # kld loss
    _ae_kld_loss = variational_loss(mu, std)
    
    # ae mel_rec loss
    _ae_mel_rec_loss = ae_mel_loss(y_mels, yhat_mels)
    
    # ae_perc_rec_loss
    _ae_perc_rec_loss = ae_perc_loss(y_wave, yhat_wave)
    
    _total_loss = 0.0
    _total_loss += _ae_mel_rec_loss * ae_rec_loss_scale * 0.5
    _total_loss += _ae_perc_rec_loss * ae_rec_loss_scale * 0.5
    _total_loss += _ae_kld_loss * ae_beta
    
    return _total_loss, _ae_mel_rec_loss, _ae_perc_rec_loss, _ae_kld_loss

# -------------------------------------------------------------------------------------------------
# Training Logic
# -------------------------------------------------------------------------------------------------

def calc_ae_beta_values():
    
    ae_beta_values = []

    for e in range(epochs):
        
        cycle_step = e % ae_beta_cycle_duration

        if cycle_step < ae_beta_min_const_duration:
            ae_beta_value = ae_min_beta
            ae_beta_values.append(ae_beta_value)
        elif cycle_step > ae_beta_cycle_duration - ae_beta_max_const_duration:
            ae_beta_value = ae_max_beta
            ae_beta_values.append(ae_beta_value)
        else:
            lin_step = cycle_step - ae_beta_min_const_duration
            ae_beta_value = ae_min_beta + (ae_max_beta - ae_min_beta) * lin_step / (ae_beta_cycle_duration - ae_beta_min_const_duration - ae_beta_max_const_duration)
            ae_beta_values.append(ae_beta_value)
            
    return ae_beta_values

ae_beta_values = calc_ae_beta_values()

ae_optimizer = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=ae_learning_rate)
ae_scheduler = torch.optim.lr_scheduler.StepLR(ae_optimizer, step_size=50, gamma=0.316) # reduce the learning every 100 epochs by a factor of 10


def ae_train_step(y_wave):
    
    batch_size = y_wave.shape[0]

    y_mels = vocos.feature_extractor(y_wave)
    
    # regroup mels
    # from: batch_size, 1, audio_mel_filter_count, audio_mel_count_vocos
    # to: batch_size, audio_mel_filter_count, audio_vae_mels_per_vocos_mels, audio_mel_count_vae
    y_mels_regrouped = y_mels.reshape(batch_size, audio_mel_filter_count, audio_vae_mels_per_vocos_mels, audio_mel_count_vae)   
    
    # permute tensor so that audio_mel_group_count can be combined with batch size
    # from: batch_size, audio_mel_filter_count, audio_vae_mels_per_vocos_mels, audio_mel_count_vae
    # to: batch_size, audio_vae_mels_per_vocos_mels, audio_mel_filter_count, audio_mel_count_vae
    y_mels_regrouped = y_mels_regrouped.permute(0, 2, 1, 3) 
    
    # reshape tensor to combine batch_size and audio_vae_mels_per_vocos_mels
    # from: batch_size, audio_vae_mels_per_vocos_mels, audio_mel_filter_count, audio_mel_count_vae
    # to: batch_size x audio_vae_mels_per_vocos_mels, audio_mel_filter_count, audio_mel_count_vae
    y_mels_regrouped = y_mels_regrouped.reshape(-1, audio_mel_filter_count, audio_mel_count_vae)
    
    # permute tensor:
    # from batch_size x audio_vae_mels_per_vocos_mels, audio_mel_filter_count, audio_mel_count_vae
    # to batch_size x audio_vae_mels_per_vocos_mels, audio_mel_count_vae, audio_mel_filter_count
    y_mels_regrouped = y_mels_regrouped.permute(0, 2, 1)
    
    # encode mels
    audio_encoder_out_mu, audio_encoder_out_std = encoder(y_mels_regrouped)
    mu = audio_encoder_out_mu
    std = torch.nn.functional.softplus(audio_encoder_out_std) + 1e-6
    decoder_input = encoder.reparameterize(mu, std)
    
    # kld loss
    _ae_kld_loss = variational_loss(mu, std)
 
    yhat_mels_regrouped = decoder(decoder_input)
    
    # ae mel rec loss
    _ae_mel_rec_loss = ae_mel_loss(y_mels_regrouped, yhat_mels_regrouped)
    
    # convert the mel grouping back to original
    
    # from batch_size x audio_vae_mels_per_vocos_mels, audio_mel_count_vae, audio_mel_filter_count
    # to batch_size x audio_vae_mels_per_vocos_mels, audio_mel_filter_count, audio_mel_count_vae
    yhat_mels_regrouped = yhat_mels_regrouped.permute(0, 2, 1)
    
    # from: batch_size x audio_vae_mels_per_vocos_mels, audio_mel_filter_count, audio_mel_count_vae
    # to: batch_size, audio_vae_mels_per_vocos_mels, audio_mel_filter_count, audio_mel_count_vae
    yhat_mels = yhat_mels_regrouped.reshape(batch_size, audio_vae_mels_per_vocos_mels, audio_mel_filter_count, audio_mel_count_vae) 
    
    # from: batch_size, audio_vae_mels_per_vocos_mels, audio_mel_filter_count, audio_mel_count_vae     
    # to: batch_size, audio_mel_filter_count, audio_vae_mels_per_vocos_mels, audio_mel_count_vae
    yhat_mels = yhat_mels.permute(0, 2, 1, 3) 
    
    # from: batch_size, audio_mel_filter_count, audio_vae_mels_per_vocos_mels, audio_mel_count_vae
    # to: batch_size, 1, audio_mel_filter_count, audio_mel_count_vocos
    yhat_mels = yhat_mels.reshape(batch_size, audio_mel_filter_count, audio_mel_count_vocos) 
    
    yhat_wave = vocos.decode(yhat_mels)
    
    # ae perc rec loss
    _ae_perc_rec_loss = ae_perc_loss(y_wave, yhat_wave.unsqueeze(1))

    _total_loss = 0.0
    _total_loss += _ae_mel_rec_loss * ae_rec_loss_scale * 0.5
    _total_loss += _ae_perc_rec_loss * ae_rec_loss_scale * 0.5
    _total_loss += _ae_kld_loss * ae_beta

    # Backpropagation
    ae_optimizer.zero_grad()
    _total_loss.backward()

    ae_optimizer.step()
    
    return _total_loss, _ae_mel_rec_loss, _ae_perc_rec_loss, _ae_kld_loss

def train(dataloader, epochs):
    
    global ae_beta
    
    loss_history = {}
    loss_history["ae train"] = []
    loss_history["ae mel"] = []
    loss_history["ae perc"] = []
    loss_history["ae kld"] = []
    loss_history["beta"] = []
    loss_history["lr"] = []
    
    for epoch in range(epochs):

        start = time.time()
        
        ae_beta = ae_beta_values[epoch]
        
        loss_history["beta"].append(ae_beta)
        loss_history["lr"].append(ae_optimizer.param_groups[0]["lr"])
        
        ae_train_loss_per_epoch = []
        ae_mel_loss_per_epoch = []
        ae_perc_loss_per_epoch = []
        ae_kld_loss_per_epoch = []
        
        for train_batch in dataloader:
            train_batch = train_batch.unsqueeze(1).to(device)
            
            _ae_loss, _ae_mel_loss, _ae_perc_loss, _ae_kld_loss = ae_train_step(train_batch)
            
            _ae_loss = _ae_loss.detach().cpu().numpy()
            _ae_mel_loss = _ae_mel_loss.detach().cpu().numpy()
            _ae_perc_loss = _ae_perc_loss.detach().cpu().numpy()
            _ae_kld_loss = _ae_kld_loss.detach().cpu().numpy()
            
            ae_train_loss_per_epoch.append(_ae_loss)
            ae_mel_loss_per_epoch.append(_ae_mel_loss)
            ae_perc_loss_per_epoch.append(_ae_perc_loss)
            ae_kld_loss_per_epoch.append(_ae_kld_loss)

        ae_train_loss_per_epoch = np.mean(np.array(ae_train_loss_per_epoch))
        ae_mel_loss_per_epoch = np.mean(np.array(ae_mel_loss_per_epoch))
        ae_perc_loss_per_epoch = np.mean(np.array(ae_perc_loss_per_epoch))
        ae_kld_loss_per_epoch = np.mean(np.array(ae_kld_loss_per_epoch))
        
        if epoch % model_save_interval == 0 and save_weights == True:
            torch.save(encoder.state_dict(), "{}encoder_weights_epoch_{}".format(save_weights_path, epoch))
            torch.save(decoder.state_dict(), "{}decoder_weights_epoch_{}".format(save_weights_path, epoch))
        
        loss_history["ae train"].append(ae_train_loss_per_epoch)
        loss_history["ae mel"].append(ae_mel_loss_per_epoch)
        loss_history["ae perc"].append(ae_perc_loss_per_epoch)
        loss_history["ae kld"].append(ae_kld_loss_per_epoch)
        
        print ('epoch {} : ae train: {:01.4f} mel {:01.4f} perc {:01.4f} kld {:01.4f} time {:01.2f}'.format(epoch + 1, ae_train_loss_per_epoch, ae_mel_loss_per_epoch, ae_perc_loss_per_epoch, ae_kld_loss_per_epoch, time.time()-start))
    
        ae_scheduler.step()
        
    return loss_history

# -------------------------------------------------------------------------------------------------
# Plot Training History
# -------------------------------------------------------------------------------------------------

def plot_training_history(loss_history, save_path):
    epochs_ = len(loss_history["ae train"])
    x = np.arange(1, epochs_ + 1)

    fig, axs = plt.subplots(3, 2, figsize=(16, 12))
    fig.suptitle("LSTM VAE Training History", fontsize=18, y=0.98)

    axs[0, 0].plot(x, loss_history["ae train"], label="Total Loss", color="tab:blue", linewidth=2)
    axs[0, 0].set_title("Total Loss")
    axs[0, 0].set_xlabel("Epochs")
    axs[0, 0].legend()

    axs[0, 1].plot(x, loss_history["ae mel"], label="Mel MSE", color="tab:green", linewidth=2)
    axs[0, 1].plot(x, loss_history["ae perc"], label="Perceptual STFT", color="tab:red", linewidth=2)
    axs[0, 1].set_title("Reconstruction Losses")
    axs[0, 1].set_xlabel("Epochs")
    axs[0, 1].legend()

    axs[1, 0].plot(x, loss_history["ae kld"], label="KL Loss", color="tab:brown", linewidth=2)
    axs[1, 0].set_title("KL Divergence")
    axs[1, 0].set_xlabel("Epochs")
    axs[1, 0].legend()

    axs[1, 1].plot(x, loss_history["beta"], label="Beta", color="tab:pink", linewidth=2)
    axs[1, 1].set_title("Beta Schedule")
    axs[1, 1].set_xlabel("Epochs")
    axs[1, 1].legend()

    axs[2, 0].plot(x, loss_history["lr"], label="Learning Rate", color="tab:cyan", linewidth=2)
    axs[2, 0].set_title("Learning Rate")
    axs[2, 0].set_xlabel("Epochs")
    axs[2, 0].legend()

    axs[2, 1].axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

def save_loss_as_csv(loss_history, csv_file_name):
    with open(csv_file_name, 'w') as csv_file:
        csv_columns = list(loss_history.keys())
        csv_row_count = len(loss_history[csv_columns[0]])
        
        csv_writer = csv.DictWriter(csv_file, fieldnames=csv_columns, delimiter=',', lineterminator='\n')
        csv_writer.writeheader()
    
        for row in range(csv_row_count):
        
            csv_row = {}
        
            for key in loss_history.keys():
                csv_row[key] = loss_history[key][row]

            csv_writer.writerow(csv_row)

# -------------------------------------------------------------------------------------------------
# Create Latent Space Plot
# -------------------------------------------------------------------------------------------------

def create_2d_latent_space_representation(waveform, max_windows=2000):
    
    encoder.eval()
    
    waveform_length = waveform.shape[1]
    audio_window_offset_local = audio_window_length_vocos // 2
    audio_window_count = int(waveform_length - audio_window_length_vocos) // audio_window_offset_local
    audio_window_count = min(audio_window_count, max_windows)
    
    encodings = []
    
    with torch.no_grad():
        for i in range(audio_window_count):
            
            window_start = i * audio_window_offset_local
            window_end = window_start + audio_window_length_vocos
            
            target_audio = waveform[:, window_start:window_end]
            
            audio_features = vocos.feature_extractor(target_audio.to(device))
            audio_encoder_in = audio_features[:, :, -audio_mel_count_vae:].permute(0, 2, 1)
            
            audio_encoder_out_mu, audio_encoder_out_std = encoder(audio_encoder_in)
            mu = audio_encoder_out_mu
            std = torch.nn.functional.softplus(audio_encoder_out_std) + 1e-6
            audio_encoder_out = encoder.reparameterize(mu, std)
            
            encodings.append(audio_encoder_out.detach().cpu())
    
    encoder.train()
    
    encodings = torch.cat(encodings, dim=0).numpy()
    tsne = TSNE(n_components=2, n_iter=5000, verbose=1)
    z_tsne = tsne.fit_transform(encodings)
    return z_tsne

def create_2d_latent_space_image(z_tsne, highlight_window_ranges, file_name):
    z_tsne_x = z_tsne[:, 0]
    z_tsne_y = z_tsne[:, 1]

    plot_colors = ["green", "red", "blue", "magenta", "orange"]
    plt.figure()
    fig, ax = plt.subplots()
    ax.scatter(z_tsne_x, z_tsne_y, s=0.5, c="grey", alpha=0.5)

    for hI, hR in enumerate(highlight_window_ranges):
        ax.scatter(z_tsne_x[hR[0]:hR[1]], z_tsne_y[hR[0]:hR[1]], s=2.0, c=plot_colors[hI % len(plot_colors)], alpha=0.6)

    ax.set_xlabel("c1")
    ax.set_ylabel("c2")
    fig.savefig(file_name, dpi=300)
    plt.close()

# -------------------------------------------------------------------------------------------------
# Load Reference Waveform for Inference / Latent Space Exploration
# -------------------------------------------------------------------------------------------------

test_waveform, _ = torchaudio.load(audio_file_path + audio_files[0])

# -------------------------------------------------------------------------------------------------
# Train / History Plot / Latent Space Plot
# -------------------------------------------------------------------------------------------------

if save_weights:
    loss_history = train(dataloader, epochs)

    save_loss_as_csv(loss_history, "{}history_{}.csv".format(save_history_path, epochs))
    plot_training_history(loss_history, "{}history_{}.png".format(save_history_path, epochs))

    # save model weights
    torch.save(encoder.state_dict(), "{}encoder_weights_epoch_{}".format(save_weights_path, epochs))
    torch.save(decoder.state_dict(), "{}decoder_weights_epoch_{}".format(save_weights_path, epochs))

    z_tsne = create_2d_latent_space_representation(test_waveform)
    create_2d_latent_space_image(z_tsne, [], "{}latent_space_plot_epoch_{}.png".format(save_path, epochs))

# -------------------------------------------------------------------------------------------------
# Inference
# -------------------------------------------------------------------------------------------------

def create_ref_audio(waveform, file_name):

    torchaudio.save("{}".format(file_name), waveform, audio_sample_rate)

def create_voc_audio(waveform, file_name):
    
    waveform_length = waveform.shape[1]
    audio_window_offset = audio_window_length_vocos // 2
    audio_window_env = torch.hann_window(audio_window_length_vocos)
    
    audio_window_count = int(waveform_length - audio_window_length_vocos) // audio_window_offset
    pred_audio_sequence = torch.zeros((waveform_length), dtype=torch.float32)

    for i in range(audio_window_count):
        
        window_start = i * audio_window_offset
        window_end = window_start + audio_window_length_vocos
        
        target_audio = waveform[:, window_start:window_end]
        
        with torch.no_grad():
            audio_features = vocos.feature_extractor(target_audio.to(device))
            voc_audio = vocos.decode(audio_features).detach().cpu()

        pred_audio_sequence[i*audio_window_offset:i*audio_window_offset + audio_window_length_vocos] += voc_audio[0] * audio_window_env

    torchaudio.save("{}".format(file_name), torch.reshape(pred_audio_sequence, (1, -1)), audio_sample_rate)

def create_pred_audio(waveform, file_name):
    
    encoder.eval()
    decoder.eval()
    
    with torch.no_grad():
        
        batch_size = 1
    
        waveform_length = waveform.shape[1]
        audio_window_offset = audio_window_length_vocos // 2
        audio_window_env = torch.hann_window(audio_window_length_vocos)
        
        audio_window_count = int(waveform_length - audio_window_length_vocos) // audio_window_offset
        pred_audio_sequence = torch.zeros((waveform_length), dtype=torch.float32)
        
        for i in range(audio_window_count):
            
            window_start = i * audio_window_offset
            window_end = window_start + audio_window_length_vocos
            
            waveform_window = waveform[:, window_start:window_end]
            
            y_wave = waveform_window.to(device)
            
            y_mels = vocos.feature_extractor(y_wave)
            
            y_mels_regrouped = y_mels.reshape(batch_size, audio_mel_filter_count, audio_vae_mels_per_vocos_mels, audio_mel_count_vae)               
            y_mels_regrouped = y_mels_regrouped.permute(0, 2, 1, 3) 
            y_mels_regrouped = y_mels_regrouped.reshape(-1, audio_mel_filter_count, audio_mel_count_vae)
            y_mels_regrouped = y_mels_regrouped.permute(0, 2, 1)
            
            audio_encoder_out_mu, audio_encoder_out_std = encoder(y_mels_regrouped)
            mu = audio_encoder_out_mu
            std = torch.nn.functional.softplus(audio_encoder_out_std) + 1e-6
            decoder_input = encoder.reparameterize(mu, std)
            
            yhat_mels_regrouped = decoder(decoder_input)
            
            yhat_mels_regrouped = yhat_mels_regrouped.permute(0, 2, 1)
            yhat_mels = yhat_mels_regrouped.reshape(batch_size, audio_vae_mels_per_vocos_mels, audio_mel_filter_count, audio_mel_count_vae) 
            yhat_mels = yhat_mels.permute(0, 2, 1, 3)
            yhat_mels = yhat_mels.reshape(batch_size, audio_mel_filter_count, audio_mel_count_vocos) 
            
            yhat_wave = vocos.decode(yhat_mels)
            
            yhat_wave = yhat_wave.detach().cpu()
            
            pred_audio_sequence[i*audio_window_offset:i*audio_window_offset + audio_window_length_vocos] += yhat_wave[0] * audio_window_env

    torchaudio.save("{}".format(file_name), torch.reshape(pred_audio_sequence, (1, -1)), audio_sample_rate)

    encoder.train()
    decoder.train()

def encode_audio(waveform):
    
    encoder.eval()
    
    waveform_length = waveform.shape[1]
    audio_window_offset_local = audio_window_length_vocos // 2
    audio_window_count = int(waveform_length - audio_window_length_vocos) // audio_window_offset_local
    
    latent_vectors = []

    for i in range(audio_window_count):
        
        window_start = i * audio_window_offset_local
        window_end = window_start + audio_window_length_vocos
        
        target_audio = waveform[:, window_start:window_end]
        
        with torch.no_grad():
            audio_features = vocos.feature_extractor(target_audio.to(device))
            audio_encoder_in = audio_features[:, :, -audio_mel_count_vae:].permute(0, 2, 1)
            
            audio_encoder_out_mu, audio_encoder_out_std = encoder(audio_encoder_in)
            mu = audio_encoder_out_mu
            std = torch.nn.functional.softplus(audio_encoder_out_std) + 1e-6
            audio_encoder_out = encoder.reparameterize(mu, std)
            
        latent_vector = audio_encoder_out.squeeze(0)
        latent_vector = latent_vector.detach().cpu().numpy()
    
        latent_vectors.append(latent_vector)
    
    encoder.train()
        
    return latent_vectors

def decode_audio_encodings(encodings, file_name):
    
    decoder.eval()
    
    audio_window_offset_local = audio_window_length_vocos // 2
    audio_window_env = torch.hann_window(audio_window_length_vocos)
    
    audio_window_count = len(encodings)
    waveform_length = audio_window_count * audio_window_offset_local + audio_window_length_vocos
    
    pred_audio_sequence = torch.zeros((waveform_length), dtype=torch.float32)
    
    for i in range(audio_window_count):
        
        window_start = i * audio_window_offset_local
        window_end = window_start + audio_window_length_vocos

        with torch.no_grad():

            audio_decoder_in = torch.Tensor(encodings[i]).unsqueeze(0).to(device)
            audio_decoder_out = decoder(audio_decoder_in)
            
            audio_features_pred = audio_decoder_out.permute(0, 2, 1).detach().cpu()
            
            pred_audio = vocos.decode(audio_features_pred)

        pred_audio_sequence[i*audio_window_offset_local:i*audio_window_offset_local + audio_window_length_vocos] += pred_audio[0] * audio_window_env

    torchaudio.save("{}".format(file_name), torch.reshape(pred_audio_sequence, (1, -1)), audio_sample_rate)

    decoder.train()

# -------------------------------------------------------------------------------------------------
# Create Ref, Vocos, and Reconstructed Audio
# -------------------------------------------------------------------------------------------------

test_start_times_sec = [ 20, 120, 240 ]
test_duration_sec = 20

for test_start_time_sec in test_start_times_sec:
    start_time_frames = test_start_time_sec * audio_sample_rate
    end_time_frames = start_time_frames + test_duration_sec * audio_sample_rate

    create_ref_audio(test_waveform[:, start_time_frames:end_time_frames], "results/audio/audio_ref_{}-{}.wav".format(test_start_time_sec, (test_start_time_sec + test_duration_sec)))
    create_voc_audio(test_waveform[:, start_time_frames:end_time_frames], "results/audio/audio_voc_{}-{}.wav".format(test_start_time_sec, (test_start_time_sec + test_duration_sec)))
    create_pred_audio(test_waveform[:, start_time_frames:end_time_frames], "results/audio/audio_pred_{}-{}_epoch_{}_.wav".format(test_start_time_sec, (test_start_time_sec + test_duration_sec), epochs))

# -------------------------------------------------------------------------------------------------
# Reconstruct Original Waveform From Latent Encodings
# -------------------------------------------------------------------------------------------------

test_start_times_sec = [ 20, 120, 240 ]
test_duration_sec = 20

for test_start_time_sec in test_start_times_sec:

    start_time_frames = test_start_time_sec * audio_sample_rate
    end_time_frames = start_time_frames + test_duration_sec * audio_sample_rate
        
    latent_vectors = encode_audio(test_waveform[:, start_time_frames:end_time_frames])
    decode_audio_encodings(latent_vectors, "{}rec_audio_epochs_{}_audio_{}-{}.wav".format(save_audio_path, epochs, test_start_time_sec, test_duration_sec))

# -------------------------------------------------------------------------------------------------
# Random Walk in Latent Space
# -------------------------------------------------------------------------------------------------

test_start_times_sec = [ 20, 120, 240 ]
test_duration_sec = 20

for test_start_time_sec in test_start_times_sec:

    start_time_frames = test_start_time_sec * audio_sample_rate
    end_time_frames = start_time_frames + test_duration_sec * audio_sample_rate

    audio_window_offset_walk = audio_window_length_vocos // 2

    latent_vectors = encode_audio(test_waveform[:, start_time_frames:start_time_frames + audio_window_length_vocos + audio_window_offset_walk])
    latent_vectors = latent_vectors[:1]

    audio_window_count = int(test_duration_sec * audio_sample_rate - audio_window_length_vocos) // audio_window_offset_walk - 1

    for window_index in range(audio_window_count):
        random_step = (np.random.random((latent_dim)).astype(np.float32) - 0.5) * 0.2
        latent_vectors.append(latent_vectors[window_index] + random_step)

    decode_audio_encodings(latent_vectors, "{}randwalk_audio_epochs_{}_audio_{}-{}.wav".format(save_audio_path, epochs, test_start_time_sec, test_duration_sec))

# -------------------------------------------------------------------------------------------------
# Sequence Offset Following
# -------------------------------------------------------------------------------------------------

test_start_times_sec = [ 20, 120, 240 ]
test_duration_sec = 20

for test_start_time_sec in test_start_times_sec:

    start_time_frames = test_start_time_sec * audio_sample_rate
    end_time_frames = start_time_frames + test_duration_sec * audio_sample_rate

    latent_vectors = encode_audio(test_waveform[:, start_time_frames:end_time_frames])

    offset_encodings = []

    for index in range(len(latent_vectors)):
        sin_value = np.sin(index / max(1, (len(latent_vectors) - 1)) * np.pi * 4.0)
        offset = np.ones(shape=(latent_dim), dtype=np.float32) * sin_value * 1.0
        offset_encoding = latent_vectors[index] + offset
        offset_encodings.append(offset_encoding)
        
    decode_audio_encodings(offset_encodings, "{}offset_audio_epochs_{}_audio_{}-{}.wav".format(save_audio_path, epochs, test_start_time_sec, test_duration_sec))

# -------------------------------------------------------------------------------------------------
# Interpolate Two Original Sequences
# -------------------------------------------------------------------------------------------------

test1_start_times_sec = [ 20, 120, 240 ]
test2_start_times_sec = [ 60, 160, 280 ]
test_duration_sec = 20

for test1_start_time_sec, test2_start_time_sec in zip(test1_start_times_sec, test2_start_times_sec):

    start1_time_frames = test1_start_time_sec * audio_sample_rate
    end1_time_frames = start1_time_frames + test_duration_sec * audio_sample_rate

    start2_time_frames = test2_start_time_sec * audio_sample_rate
    end2_time_frames = start2_time_frames + test_duration_sec * audio_sample_rate

    latent_vectors_1 = encode_audio(test_waveform[:, start1_time_frames:end1_time_frames])
    latent_vectors_2 = encode_audio(test_waveform[:, start2_time_frames:end2_time_frames])

    mix_encodings = []
    mix_count = min(len(latent_vectors_1), len(latent_vectors_2))

    for index in range(mix_count):
        mix_factor = index / max(1, (mix_count - 1))
        mix_encoding = latent_vectors_1[index] * (1.0 - mix_factor) + latent_vectors_2[index] * mix_factor
        mix_encodings.append(mix_encoding)

    decode_audio_encodings(mix_encodings, "{}mix_audio_epochs_{}_audio1_{}-{}_audio2_{}-{}.wav".format(save_audio_path, epochs, test1_start_time_sec, test1_start_time_sec + test_duration_sec, test2_start_time_sec, test2_start_time_sec + test_duration_sec))
