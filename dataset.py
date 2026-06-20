import random
from torch.utils.data import Dataset
from image import load_data

class DatasetImage(Dataset):
    def __init__(self, root, shuffle=True, transform=None, train=False, seen=0, batch_size=1, num_workers=4):
        self.lines = list(root)
        if shuffle:
            random.shuffle(self.lines)
            
        self.nSamples = len(self.lines) # tổng số ảnh
        self.transform = transform
        self.train = train 
        self.seen = seen # số ảnh mô hinh đã thấy
        self.batch_size = batch_size
        self.num_workers = num_workers
        
    # tổng số ảnh trong dataset, dùng để biết một epoch có bao nhiêu bước lặp
    def __len__(self):
        return self.nSamples
    
    #  lấy một ảnh và nhãn tương ứng
    def __getitem__(self, index):
        assert index < len(self), 'index range error' 
        
        img_path = self.lines[index] # lấy đường dẫn ảnh theo chỉ số index
        img,target = load_data(img_path, self.train) # load ảnh và nhãn tương ứng
        if self.transform is not None:
            img = self.transform(img)
            
        return img, target