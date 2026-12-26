import numpy as np
import torch

from mask_ab import centered_course_motion, masked_loss
from data_glob_heading import HeadingDataset
from transformations import RandomHoriRotateSeq

pos=np.zeros((600,3))
pos[200:400,0]=np.arange(200)/100
pos[400:,0]=pos[399,0]
_,mask=centered_course_motion(pos)
assert not mask[:100].any() and not mask[-100:].any()
assert mask[300] and not mask[499] and mask.any() and not mask.all()
_, stationary=centered_course_motion(pos*0)
assert not stationary.any()
p=torch.ones((1,2,2),requires_grad=True)
truth=torch.zeros_like(p)
empty=masked_loss(p,truth,torch.zeros((1,2),dtype=torch.bool))
empty.backward()
assert empty.item()==0 and torch.equal(p.grad,torch.zeros_like(p))
assert torch.isclose(masked_loss(p,truth,torch.tensor([[True,False]])),torch.sqrt(torch.tensor(2.)))
ds=HeadingDataset.__new__(HeadingDataset)
ds.index_map=[[0,400]]
ds.window_size=200
ds.random_shift=0
ds.features=[np.zeros((600,6))]
ds.targets=[np.column_stack((mask,np.zeros(len(mask))))]
ds.velocities=[np.zeros((600,2))]
ds.transform=RandomHoriRotateSeq([0,3,6],[0,2])
_, rotated, _, sid, end=ds[0]
assert sid==0 and np.allclose(np.linalg.norm(rotated,axis=1),mask[end-200:end])
print('Stationary, mixed motion, centered edges and crop/rotation alignment passed.')
