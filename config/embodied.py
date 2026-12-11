optimizer_wrapper = dict(
    optimizer = dict(
        type='AdamW',
        lr=2e-4,
        weight_decay=0.01,
    ),
    paramwise_cfg=dict(
        custom_keys={
            'backbone': dict(lr_mult=0.1)}
    ),
)
grad_max_norm = 35
amp = False
seed = 1
print_freq = 1
eval_freq = 10
max_epochs = 10
load_from = None
find_unused_parameters = True
track_running_stats = True
flag_depthanything_as_gt = False

ignore_label = 0
empty_idx = 12
cls_dims = 13

pc_range = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]
scale_range = [0.01, 0.08]
image_size = [480, 640]
resize_lim = [1.0, 1.0]
num_frames = 1
offset = 0
grad_frames = None

_dim_ = 96
num_cams = 1
num_heads = 3
num_levels = 4
num_anchor = 16200
num_anchor_init = 8100
num_cross_layer = 3
num_self_layer = 3
num_decoder_fillhead = 2
semantics_activation = 'identity'
use_camera_embed = False

model = dict(
    type='VGGTGaussianSegmentorOnlineVoxel',
    voxel_bayes_cfg=dict(
        update_mode='dirichlet',
        class_init_alpha=1e-6,
        sparse_storage=True,
    ),
    global_cuda_kwargs=dict(
        scale_multiplier=3,
        H=200, W=220, D=90,
        pc_min=[-51.2, -51.2, -5.0],
        grid_size=0.08),
)


loss = dict(
    type='MultiLoss',
    loss_cfgs=[
        dict(
            type='FocalLoss',
            weight=100.0,
            gamma=2.0,
            alpha=0.25,
            cls_freq=[5080655412, 722756, 44793226, 41084591, 3416464, 21897101, 10609339, 13846320, 23470172, 263393, 30949122, 9871618, 3196722886],
            ignore_label=ignore_label,
            input_dict={
                'pred': 'ce_input',
                'target': 'ce_label',
                'fov_mask': 'fov_mask'}),
        dict(
            type='LovaszLoss',
            weight=1.0,
            ignore_label=ignore_label,
            input_dict={
                'lovasz_input': 'ce_input',
                'lovasz_label': 'ce_label',
                'fov_mask': 'fov_mask'}),
        dict(
            type='Sem_Scal_Loss',
            weight=1.0,
            ignore_label=ignore_label,
            sem_cls_range=[1, 12],
            input_dict={
                'pred': 'ce_input',
                'ssc_target': 'ce_label',
                'fov_mask': 'fov_mask'}),
        dict(
            type='Geo_Scal_Loss',
            weight=1.0,
            empty_idx=empty_idx,
            ignore_label=ignore_label,
            input_dict={
                'pred': 'ce_input',
                'ssc_target': 'ce_label',
                'fov_mask': 'fov_mask'}),
    ]
)

data_path = './data/occscannet'

train_dataset_config = dict(
    type='Scannet_Online_SceneOcc_Dataset',
    num_frames=num_frames,
    empty_idx=empty_idx,
    phase='train',
    num_pts=num_anchor_init,
    data_tag='base',
    vggt_image_preprocess=True,
)

val_dataset_config = dict(
    type='Scannet_Online_SceneOcc_Dataset',
    num_frames=num_frames,
    empty_idx=empty_idx,
    phase='test',
    num_pts=num_anchor_init,
    data_tag='base',
    vggt_image_preprocess=True,
)

train_wrapper_config = dict(
    type='Scannet_Online_SceneOcc_DatasetWrapper_VGGT',
    final_dim=[480, 640],
    resize_lim=resize_lim,
    phase='train',
)

val_wrapper_config = dict(
    type='Scannet_Online_SceneOcc_DatasetWrapper_VGGT',
    final_dim=[480, 640],
    resize_lim=resize_lim,
    phase='test',
)

train_loader_config = dict(
    batch_size=2,
    shuffle=True,
    num_workers=5,
)

val_loader_config = dict(
    batch_size=1,
    shuffle=False,
    num_workers=0,
)
