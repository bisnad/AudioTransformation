# AI-Toolbox - Audio Transformation

The Audio Transformation category of the AI Toolbox contains Python-based generative models trained on log-mel spectrogram representations of audio. These variational autoencoders encode short spectrogram sequences into compact latent vectors and decode them back into spectrograms for waveform reconstruction.

Two architectures are available: LSTM-based VAEs emphasize ordered temporal evolution and can support variable-length sequences, potentially producing smoother frame-to-frame reconstructions. CNN-based VAEs treat spectrograms as time–frequency patches, offering efficient multiscale compression and strong preservation of local harmonic and transient structure. Both enable audio transformation and novel sound generation through manipulation and exploration of the latent space.

The following tools are available:

- [vae_vocos_v2](vae_vocos_v2)

  Python-based tools for training a LSTM-based or CNN-based VAE on audio data.  

- [vae_vocos_interactive_dims](vae_vocos_interactive_dims)

  A Python-based tool that employ a previously trained audio VAE to generate synthetic audio in real-time. Here, the generation of synthetic audio can be controlled by mixing and/or adding an offset to the audio encodings.

- [vae_vocos_interactive_map](vae_vocos_interactive_map)

  A Python-based tool that employ a previously trained audio VAE to generate synthetic audio in real-time. Here, the generation of synthetic audio can be controlled by drawing trajectories within the space of latent representations.
