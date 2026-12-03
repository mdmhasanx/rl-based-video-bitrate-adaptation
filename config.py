"""Default settings. Override cfg values in main.ipynb before calling functions."""

cfg = {'experiment_name': 'dqn_packet_traces',
 'seed': 0,
 'device': 'cpu',
 'torch_threads': 1,
 'environment': {'decision_seconds': 0.1,
                 'deadline_seconds': 0.1,
                 'fps': 30.0,
                 'history': 4,
                 'bitrates_mbps': [2.0, 4.0, 9.0, 16.0],
                 'beta': 2.0,
                 'switching_weight': 0.1,
                 'delay_feedback': True,
                 'frame_std_fraction': 0.105,
                 'frame_min_fraction': 0.5,
                 'frame_max_fraction': 1.5,
                 # x264 output lags the target bitrate (fitted to the 4K sender log).
                 # Set both to 0 for the original instant-switch encoder.
                 'encoder_tau_up_seconds': 0.7,
                 'encoder_tau_down_seconds': 0.3,
                 # Radio loss per packet of this size (rtph264pay MTU 1400 B): a frame
                 # is lost if any of its packets is, as receiver.py counts frames.
                 # 0: the whole frame is lost with the loss rate instead.
                 'loss_packet_bytes': 1400},
 # Packet traces (packet_trace.py --bin 0.1): measured one-way delay and loss
 # are applied after the sender queue. Set radio_delay_loss False for capacity only.
 'network': {'radio_delay_loss': True,
             'packet_directory': 'packet_traces_100ms',
             'loss_window_seconds': 1.0},
 'dqn': {'learning_rate': 0.0005,
         'gamma': 0.95,
         'buffer_size': 50000,
         'learning_starts': 1000,
         'batch_size': 64,
         'train_freq': 4,
         'gradient_steps': 1,
         'target_update_interval': 1000,
         'exploration_fraction': 0.5,
         'exploration_initial_eps': 1.0,
         'exploration_final_eps': 0.05,
         'policy_kwargs': {'net_arch': [64, 64]}},
 'oracle': {'horizon': 3, 'scenarios': 32, 'planning_seed': 4001, 'gamma': 0.95},
 'training': {'steps': 200000,
              'validate_every': 50000,
              'save_every': 25000,
              'progress_bar': True,
              'varying_cv': 0.1,
              'low_service_bps': 9000000.0},
 'data': {'root': 'data/traces_sampled_capacity_every_100ms',
          # 50 x 600 s traces stitched from train runs that have packet traces
          # (traces_100ms.zip, bins_long/train). train_long has no packet traces.
          'training_folder': 'bins_long/train',
          'test_folder': 'test',
          'validation_fraction': 0.1,
          'split_seed': 42,
          'validation_frame_seeds': [9100],
          # Filled in by data.prepare_data(cfg):
          'trace_directory': 'data/traces_sampled_capacity_every_100ms',
          'split_file': 'data/traces_sampled_capacity_every_100ms/splits/bins_long_val0.1_seed42.json',
          'validation_names': []},
 'evaluation': {'trace_names': ['lg100_50'],
                'frame_seeds': [5280],
                'controllers': ['2 Mbps',
                                '16 Mbps',
                                'DQN',
                                'Current-capacity planning oracle']},
 'paths': {'weights': 'weights', 'results': 'results'},
 'plots': {'figsize': [14, 23], 'dpi': 150}}
