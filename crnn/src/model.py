from torch import nn
from torch.nn import Conv2d, MaxPool2d, BatchNorm2d, ReLU


class BidirectionalLSTM(nn.Module):
    def __init__(self, nIn, nHidden, nOut):
        super(BidirectionalLSTM, self).__init__()
        self.rnn = nn.LSTM(nIn, nHidden, bidirectional=True)
        self.embedding = nn.Linear(nHidden * 2, nOut)

    def forward(self, input):
        self.rnn.flatten_parameters()
        recurrent, _ = self.rnn(input)      # (T, B, nHidden * 2)
        output = self.embedding(recurrent)
        return output


class BaseCRNN(nn.Module):
    def __init__(self, nHidden, num_classes):
        super(BaseCRNN, self).__init__()

        self.relu = ReLU(inplace=True)

        self.conv0 = Conv2d(1, 64, kernel_size=3, stride=1, padding=1)
        self.conv1 = Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
        self.conv2 = Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.conv3 = Conv2d(128, 128, kernel_size=3, stride=1, padding=1)
        self.conv4 = Conv2d(128, 256, kernel_size=3, stride=1, padding=1)
        self.conv5 = Conv2d(256, 256, kernel_size=3, stride=1, padding=1)
        self.conv6 = Conv2d(256, 512, kernel_size=3, stride=1, padding=1)
        self.conv7 = Conv2d(512, 512, kernel_size=7, stride=1, padding=1)

        self.pool1 = MaxPool2d(kernel_size=2, stride=2)
        self.pool2 = MaxPool2d(kernel_size=2, stride=(2, 1))
        self.pool3 = MaxPool2d(kernel_size=2, stride=(2, 1))
        self.pool4 = MaxPool2d(kernel_size=2, stride=(3, 1))

        self.bn1 = BatchNorm2d(64)
        self.bn2 = BatchNorm2d(128)
        self.bn3 = BatchNorm2d(256)
        self.bn4 = BatchNorm2d(512)

        self.rnn = nn.Sequential(
            BidirectionalLSTM(512, nHidden, nHidden),
            BidirectionalLSTM(nHidden, nHidden, num_classes),
        )

    def forward(self, src):
        x = self.relu(self.conv0(src))
        x = self.bn1(self.pool1(self.relu(self.conv1(x))))
        x = self.relu(self.conv2(x))
        x = self.bn2(self.pool2(self.relu(self.conv3(x))))
        x = self.relu(self.conv4(x))
        x = self.bn3(self.pool3(self.relu(self.conv5(x))))
        x = self.relu(self.conv6(x))
        x = self.bn4(self.pool4(self.relu(self.conv7(x))))

        b, c, h, w = x.size()
        assert h == 1, f"the height of conv must be 1, got {h}"
        x = x.squeeze(2)                # [B, C, W]
        x = x.permute(2, 0, 1)          # [W, B, C]
        logits = self.rnn(x)            # [W, B, num_classes]
        output = nn.functional.log_softmax(logits.float(), dim=2)
        return output.permute(1, 0, 2).contiguous()  # [B, T, num_classes]
