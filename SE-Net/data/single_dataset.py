from data.base_dataset import BaseDataset, get_transform, get_params, get_transform_mask
from data.image_folder import make_dataset
from PIL import Image
import torch
import os


class SingleDataset(BaseDataset):
    """This dataset class can load a set of images specified by the path --dataroot /path/to/data.

    It can be used for generating CycleGAN results only for one side with the model option '-model test'.
    """

    def __init__(self, opt):
        """Initialize this dataset class.

        Parameters:
            opt (Option class) -- stores all the experiment flags; needs to be a subclass of BaseOptions
        """
        BaseDataset.__init__(self, opt)
        if os.path.exists(opt.dataroot):
            self.A_paths = sorted(make_dataset(opt.dataroot, opt.max_dataset_size))
        else:
            imglistA = 'datasets/list/%s/%s.txt' % (opt.phase+'A', opt.dataroot)
            self.A_paths = sorted(open(imglistA, 'r').read().splitlines())
        self.input_nc = self.opt.output_nc if self.opt.direction == 'BtoA' else self.opt.input_nc

    def __getitem__(self, index):
        """Return a data point and its metadata information.

        Parameters:
            index - - a random integer for data indexing

        Returns a dictionary that contains A and A_paths
            A(tensor) - - an image in one domain
            A_paths(str) - - the path of the image
        """
        A_path = self.A_paths[index]
        A_img = Image.open(A_path).convert('RGB')
        # mask_path = self.mask_paths[index]
        # mask_img = Image.open(mask_path).convert('RGB')
        new_size = (512, 512)
        A_img = A_img.resize(new_size)
        print(A_img.size)
        self.opt.W, self.opt.H = A_img.size
        transform_params_A = get_params(self.opt, A_img.size)
        A = get_transform(self.opt, transform_params_A, grayscale=(self.opt.input_nc == 1))(A_img)
        # mask = get_transform(self.opt, transform_params_A, grayscale=(self.opt.output_nc == 1))(mask_img)
        item = {'A': A, 'A_paths': A_path}


        return item

    def __len__(self):
        """Return the total number of images in the dataset."""
        return len(self.A_paths)
