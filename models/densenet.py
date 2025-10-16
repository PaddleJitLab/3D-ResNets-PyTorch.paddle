import math
from collections import OrderedDict

import paddle


class _DenseLayer(paddle.nn.Sequential):
    def __init__(self, num_input_features, growth_rate, bn_size, drop_rate):
        super().__init__()
        self.add_sublayer(
            name="norm1",
            sublayer=paddle.nn.BatchNorm3D(num_features=num_input_features),
        )
        self.add_sublayer(name="relu1", sublayer=paddle.nn.ReLU())
        self.add_sublayer(
            name="conv1",
            sublayer=paddle.nn.Conv3d(
                num_input_features,
                bn_size * growth_rate,
                kernel_size=1,
                stride=1,
                bias=False,
            ),
        )
        self.add_sublayer(
            name="norm2",
            sublayer=paddle.nn.BatchNorm3D(num_features=bn_size * growth_rate),
        )
        self.add_sublayer(name="relu2", sublayer=paddle.nn.ReLU())
        self.add_sublayer(
            name="conv2",
            sublayer=paddle.nn.Conv3d(
                bn_size * growth_rate,
                growth_rate,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),
        )
        self.drop_rate = drop_rate

    def forward(self, x):
        new_features = super().forward(x)
        if self.drop_rate > 0:
            new_features = paddle.nn.functional.dropout(
                x=new_features, p=self.drop_rate, training=self.training
            )
        return paddle.cat([x, new_features], 1)


class _DenseBlock(paddle.nn.Sequential):
    def __init__(self, num_layers, num_input_features, bn_size, growth_rate, drop_rate):
        super().__init__()
        for i in range(num_layers):
            layer = _DenseLayer(
                num_input_features + i * growth_rate, growth_rate, bn_size, drop_rate
            )
            self.add_sublayer(name="denselayer{}".format(i + 1), sublayer=layer)


class _Transition(paddle.nn.Sequential):
    def __init__(self, num_input_features, num_output_features):
        super().__init__()
        self.add_sublayer(
            name="norm", sublayer=paddle.nn.BatchNorm3D(num_features=num_input_features)
        )
        self.add_sublayer(name="relu", sublayer=paddle.nn.ReLU())
        self.add_sublayer(
            name="conv",
            sublayer=paddle.nn.Conv3d(
                num_input_features,
                num_output_features,
                kernel_size=1,
                stride=1,
                bias=False,
            ),
        )
        self.add_sublayer(
            name="pool",
            sublayer=paddle.nn.AvgPool3D(kernel_size=2, stride=2, exclusive=False),
        )


class DenseNet(paddle.nn.Layer):
    """Densenet-BC model class
    Args:
        growth_rate (int) - how many filters to add each layer (k in paper)
        block_config (list of 4 ints) - how many layers in each pooling block
        num_init_features (int) - the number of filters to learn in the first convolution layer
        bn_size (int) - multiplicative factor for number of bottle neck layers
          (i.e. bn_size * k features in the bottleneck layer)
        drop_rate (float) - dropout rate after each dense layer
        num_classes (int) - number of classification classes
    """

    def __init__(
        self,
        n_input_channels=3,
        conv1_t_size=7,
        conv1_t_stride=1,
        no_max_pool=False,
        growth_rate=32,
        block_config=(6, 12, 24, 16),
        num_init_features=64,
        bn_size=4,
        drop_rate=0,
        num_classes=1000,
    ):
        super().__init__()
        self.features = [
            (
                "conv1",
                paddle.nn.Conv3d(
                    n_input_channels,
                    num_init_features,
                    kernel_size=(conv1_t_size, 7, 7),
                    stride=(conv1_t_stride, 2, 2),
                    padding=(conv1_t_size // 2, 3, 3),
                    bias=False,
                ),
            ),
            ("norm1", paddle.nn.BatchNorm3D(num_features=num_init_features)),
            ("relu1", paddle.nn.ReLU()),
        ]
        if not no_max_pool:
            self.features.append(
                ("pool1", paddle.nn.MaxPool3D(kernel_size=3, stride=2, padding=1))
            )
        self.features = paddle.nn.Sequential(OrderedDict(self.features))
        num_features = num_init_features
        for i, num_layers in enumerate(block_config):
            block = _DenseBlock(
                num_layers=num_layers,
                num_input_features=num_features,
                bn_size=bn_size,
                growth_rate=growth_rate,
                drop_rate=drop_rate,
            )
            self.features.add_sublayer(
                name="denseblock{}".format(i + 1), sublayer=block
            )
            num_features = num_features + num_layers * growth_rate
            if i != len(block_config) - 1:
                trans = _Transition(
                    num_input_features=num_features,
                    num_output_features=num_features // 2,
                )
                self.features.add_sublayer(
                    name="transition{}".format(i + 1), sublayer=trans
                )
                num_features = num_features // 2
        self.features.add_sublayer(
            name="norm5", sublayer=paddle.nn.BatchNorm3D(num_features=num_features)
        )
        # for m in self.sublayers():
        #     if isinstance(m, paddle.nn.Conv3d):
        #         m.weight = torch.nn.init.kaiming_normal(m.weight, mode="fan_out")
        #     elif isinstance(m, paddle.nn.BatchNorm3D) or isinstance(
        #         m, paddle.nn.BatchNorm2D
        #     ):
        #         m.weight.data.fill_(1)
        #         m.bias.data.zero_()
        self.classifier = paddle.nn.Linear(
            in_features=num_features, out_features=num_classes
        )
        for m in self.sublayers():
            if isinstance(m, paddle.nn.Conv3d):
                paddle.nn.init.kaiming_normal_(
                    m.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(m, paddle.nn.BatchNorm3D):
                paddle.nn.init.constant_(m.weight, 1)
                paddle.nn.init.constant_(m.bias, 0)
            elif isinstance(m, paddle.nn.Linear):
                paddle.nn.init.constant_(m.bias, 0)

    def forward(self, x):
        features = self.features(x)
        out = paddle.nn.functional.relu(x=features)
        out = paddle.nn.functional.adaptive_avg_pool3d(
            x=out, output_size=(1, 1, 1)
        ).reshape(features.shape[0], -1)
        out = self.classifier(out)
        return out


def generate_model(model_depth, **kwargs):
    assert model_depth in [121, 169, 201, 264]
    if model_depth == 121:
        model = DenseNet(
            num_init_features=64, growth_rate=32, block_config=(6, 12, 24, 16), **kwargs
        )
    elif model_depth == 169:
        model = DenseNet(
            num_init_features=64, growth_rate=32, block_config=(6, 12, 32, 32), **kwargs
        )
    elif model_depth == 201:
        model = DenseNet(
            num_init_features=64, growth_rate=32, block_config=(6, 12, 48, 32), **kwargs
        )
    elif model_depth == 264:
        model = DenseNet(
            num_init_features=64, growth_rate=32, block_config=(6, 12, 64, 48), **kwargs
        )
    return model
