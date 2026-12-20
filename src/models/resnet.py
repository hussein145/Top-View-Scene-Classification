import torch
import torch.nn as nn
from ..preprocess import build_dataloaders

class BasicBlock(nn.Module):
  expansion = 1
  def __init__(self, in_channels, out_channels, stride=1):
    super(BasicBlock, self).__init__()

    self.conv1 = nn.Conv2d(in_channels,out_channels,kernel_size=3,stride=stride,padding=1,bias=False)
    self.bn1 = nn.BatchNorm2d(out_channels)

    self.conv2 = nn.Conv2d(out_channels,out_channels,kernel_size=3,stride=1,padding=1,bias=False)
    self.bn2 = nn.BatchNorm2d(out_channels)

    self.shortcut = nn.Sequential()
    if stride != 1 or in_channels != out_channels*self.expansion:
      self.shortcut = nn.Sequential(nn.Conv2d(in_channels, out_channels*self.expansion,kernel_size=1,stride=stride,bias=False),
                                    nn.BatchNorm2d(out_channels))

  def forward(self, x):
    residual = x
    out = nn.functional.relu(self.bn1(self.conv1(x)))
    out = self.bn2(self.conv2(out))
    out += self.shortcut(residual)
    out = nn.functional.relu(out)
    return out

class BottleNeck(nn.Module):
  expansion = 4
  def __init__(self, in_channels, out_channels, stride=1):
    super(BottleNeck, self).__init__()

    self.conv1 = nn.Conv2d(in_channels,out_channels,kernel_size=1,stride=1,bias=False)
    self.bn1 = nn.BatchNorm2d(out_channels)

    self.conv2 = nn.Conv2d(out_channels,out_channels,kernel_size=3,stride=stride,padding=1,bias=False)
    self.bn2 = nn.BatchNorm2d(out_channels)

    self.conv3 = nn.Conv2d(out_channels,out_channels*self.expansion,kernel_size=1,stride=1,bias=False)
    self.bn3 = nn.BatchNorm2d(out_channels*self.expansion)

    self.shortcut = nn.Sequential()
    if stride != 1 or in_channels != out_channels*self.expansion:
      self.shortcut = nn.Sequential(nn.Conv2d(in_channels, out_channels*self.expansion,kernel_size=1,stride=stride,bias=False),
                                    nn.BatchNorm2d(out_channels*self.expansion))


  def forward(self, x):
    residual = x
    out = nn.functional.relu(self.bn1(self.conv1(x)))
    out = nn.functional.relu(self.bn2(self.conv2(out)))
    out = self.bn3(self.conv3(out))
    out += self.shortcut(residual)
    out = nn.functional.relu(out)
    return out

class ResNet(nn.Module):
  def __init__(self, block, layers, num_channels, num_classes):
    super(ResNet, self).__init__()
    self.in_channels = 64
    self.conv1 = nn.Conv2d(num_channels,64,kernel_size=7,stride=2,padding=3,bias=0)
    self.bn1 = nn.BatchNorm2d(64)
    self.mxpool = nn.MaxPool2d(kernel_size=3,stride=2,padding=1)

    self.layer1 = self.make_layer(block, layers[0], 64, stride=1)
    self.layer2 = self.make_layer(block, layers[1], 128, stride=2)
    self.layer3 = self.make_layer(block, layers[2], 256, stride=2)
    self.layer4 = self.make_layer(block, layers[3], 512, stride=2)

    self.avg_pooling = nn.AdaptiveAvgPool2d((1,1))
    self.fc = nn.Linear(block.expansion*512, num_classes)

  def make_layer(self, block, layers, out_channels, stride):
    strides = [stride]+[1]*(layers-1)
    layers = []
    for stride in strides:
      layers.append(block(self.in_channels, out_channels, stride))
      self.in_channels = out_channels*block.expansion

    return nn.Sequential(*layers)

  def forward(self, x):
    out = nn.functional.relu(self.mxpool(self.bn1(self.conv1(x))))
    out = self.layer1(out)
    out = self.layer2(out)
    out = self.layer3(out)
    out = self.layer4(out)
    out = self.avg_pooling(out)
    out = out.view(out.size(0), -1) # flattens the 4D feature map into a 2D tensor
    out = self.fc(out)
    return out

def ResNet18():
    return ResNet(BasicBlock, [2, 2, 2, 2],num_classes=11,num_channels=3)

def ResNet50():
    return ResNet(BottleNeck, [3, 4, 6, 3],num_classes=11,num_channels=3)

def ResNet34():
    return ResNet(BasicBlock, [3, 4, 6, 3],num_classes=11,num_channels=3)
