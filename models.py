import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from model_dict.densenet import DenseNet121
from model_dict.resnet import WRN56_2, ResNet20, ResNet20_tiny_imagenet
from model_dict.vgg import VGGSmall
import math

class BasicBlockGN(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, num_groups=8):
        super(BasicBlockGN, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(num_groups, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(num_groups, out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(num_groups, out_channels)
            )

    def forward(self, x):
        out = F.relu(self.gn1(self.conv1(x)))
        out = self.gn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out

    
def replace_bn_with_gn(module: nn.Module, num_groups: int = 2):
    """
    Recursively replace all nn.BatchNorm2d layers in `module` with nn.GroupNorm(num_groups, num_channels).
    This preserves the original num_features (channels).
    """
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d):
            gn = nn.GroupNorm(num_groups=num_groups, num_channels=child.num_features)
            setattr(module, name, gn)
        else:
            # Recurse
            replace_bn_with_gn(child, num_groups=num_groups)


class client_model(nn.Module):
    def __init__(self, name, n_cls, args=True):
        super(client_model, self).__init__()
        self.name = name
        self.n_cls = n_cls
        
        if self.name == 'Linear':
            [self.n_dim, self.n_out] = args
            self.fc = nn.Linear(self.n_dim, self.n_out)
          
        if self.name == 'mnist_2NN':
            # self.n_cls = 10
            self.fc1 = nn.Linear(1 * 28 * 28, 200)
            self.fc2 = nn.Linear(200, 200)
            self.fc3 = nn.Linear(200, self.n_cls)
            
        if self.name == 'emnist_NN':
            # self.n_cls = 10
            self.fc1 = nn.Linear(1 * 28 * 28, 100)
            self.fc2 = nn.Linear(100, 100)
            self.fc3 = nn.Linear(100, self.n_cls)
        
        if self.name == 'LeNet':
            # self.n_cls = 10
            self.conv1 = nn.Conv2d(in_channels=3, out_channels=64 , kernel_size=5)
            self.conv2 = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=5)
            self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
            self.fc1 = nn.Linear(64*5*5, 384) 
            self.fc2 = nn.Linear(384, 192) 
            self.fc3 = nn.Linear(192, self.n_cls)
        
        if self.name == 'DenseNet121':
            densenet = DenseNet121(num_classes=self.n_cls)
            self.model = densenet
        
        if self.name == 'ResNet20':
            model = ResNet20(num_classes=self.n_cls)
            self.model = model
        
        if self.name == 'ResNet20_tiny':
            model = ResNet20_tiny_imagenet(num_classes=self.n_cls)
            self.model = model

        if self.name == 'ViT':
            import timm
            model = timm.create_model(
                'vit_tiny_patch16_224',
                pretrained=False, 
                num_classes=self.n_cls,
                img_size=32
            )
            self.model = model

        if self.name == 'ResNet18':
            resnet18 = models.resnet18(weights=None)
            resnet18.fc = nn.Linear(512, self.n_cls)

            # Replace all BatchNorm2d with GroupNorm(num_groups=2)
            replace_bn_with_gn(resnet18, num_groups=2)

            self.model = resnet18

        if self.name == 'WideResNet':
            self.model = WRN56_2(num_classes=self.n_cls)

        if self.name == 'VGG':
            self.model = VGGSmall(num_classes=self.n_cls)
        

    def forward(self, x):
        if self.name == 'Linear':
            x = self.fc(x)
            
        if self.name == 'mnist_2NN':
            x = x.view(-1, 1 * 28 * 28)
            x = F.relu(self.fc1(x))
            x = F.relu(self.fc2(x))
            x = self.fc3(x)
  
        if self.name == 'emnist_NN':
            x = x.view(-1, 1 * 28 * 28)
            x = F.relu(self.fc1(x))
            x = F.relu(self.fc2(x))
            x = self.fc3(x)
        
        if self.name == 'LeNet':
            x = self.pool(F.relu(self.conv1(x)))
            x = self.pool(F.relu(self.conv2(x)))
            x = x.view(-1, 64*5*5)
            x = F.relu(self.fc1(x))
            x = F.relu(self.fc2(x))
            x = self.fc3(x)
        
        if self.name == 'ResNet20':
            x = self.model(x)
        
        if self.name == 'ResNet20_tiny':
            x = self.model(x)
        
        if self.name == 'DenseNet121':
            x = self.model(x)
        
        if self.name == 'ViT':
            x = self.model(x)
            
        if self.name == 'ResNet18':
            x = self.model(x)
        
        if self.name == 'WideResNet':
            x = self.model(x)

        if self.name == 'VGG':
            x = self.model(x)
        
        
        if self.name == 'femnistmodel':
            x = self.model(x)
        return x



