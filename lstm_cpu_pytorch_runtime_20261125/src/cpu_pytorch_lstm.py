"""Standard CPU LSTM with valid final output indexing."""
import torch
from src.model import Paper2019LSTMClassifier
class VariableLengthLSTM(Paper2019LSTMClassifier):
    def forward(self,x,lengths):
        assert x.device.type=='cpu' and x.dtype==torch.float32
        assert x.ndim==3 and x.shape[2]==1
        assert bool(((lengths>0)&(lengths<=x.shape[1])).all())
        output, (h_n,c_n)=self.lstm(x)
        last=output[torch.arange(x.shape[0],device=x.device),lengths.to(device=x.device,dtype=torch.long)-1]
        return self.fc(last)
