import argparse

def parse_args():
    parser = argparse.ArgumentParser(description='STEAD with QIRADS Enhancement')
    parser.add_argument('--rgb_list', default='ucf_x3d_train.txt', help='list of rgb features ')
    parser.add_argument('--test_rgb_list', default='ucf_x3d_test.txt', help='list of test rgb features ')

    parser.add_argument('--comment', default='tiny', help='comment for the ckpt name of the training')

    parser.add_argument('--dropout_rate', type=float, default=0.4, help='dropout rate')
    parser.add_argument('--attn_dropout_rate', type=float, default=0.1, help='attention dropout rate')
    parser.add_argument('--lr', type=str, default=2e-4, help='learning rates for steps default:2e-4')
    parser.add_argument('--batch_size', type=int, default=16, help='number of instances in a batch of data (default: 16)')

    parser.add_argument('--model_name', default='model', help='name to save model')
    parser.add_argument('--model_arch', default='fast', help='base or fast')
    parser.add_argument('--pretrained_ckpt', default= None, help='ckpt for pretrained model (for training)')
    parser.add_argument('--max_epoch', type=int, default=30, help='maximum iteration to train (default: 10)')
    parser.add_argument('--warmup', type=int, default=1, help='number of warmup epochs')

    # QIRADS-specific arguments
    parser.add_argument('--use_qirads', type=bool, default=True, help='enable QIRADS adversarial defense framework')
    parser.add_argument('--qirads_all_defenses', type=bool, default=True, help='enable all QIRADS defense mechanisms')
    parser.add_argument('--riemannian_manifold_dim', type=int, default=64, help='dimension of Riemannian manifold')
    parser.add_argument('--topological_max_dim', type=int, default=2, help='maximum topological dimension')
    parser.add_argument('--quantum_temporal_length', type=int, default=16, help='temporal length for quantum entanglement')
    parser.add_argument('--causal_spatial_regions', type=int, default=100, help='number of spatial regions for causal analysis')
    parser.add_argument('--info_feature_scales', nargs='+', type=int, default=[32, 64, 128, 192], help='feature scales for information theoretic defense')
    parser.add_argument('--geometric_complexity_schedule', nargs='+', type=float, default=[0.0, 0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 1.0], help='progressive geometric hardening schedule')
    parser.add_argument('--adversarial_threshold', type=float, default=0.5, help='threshold for adversarial detection')
    parser.add_argument('--defense_coordination', type=bool, default=True, help='enable defense coordination')

    args = parser.parse_args()
    return args
