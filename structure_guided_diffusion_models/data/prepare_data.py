import numpy as np
from PIL import Image, ImageDraw
import math
import random
import os
import cv2


# generate_mask(output_mask_path='1.png', hole_range=[0.1, 0.4])

def two_image_join_by_mask(img1_path, mask_path, output_image_path):

    img1 = np.array(Image.open(img1_path).convert("RGB"))
    img1 = cv2.resize(img1, (256, 256), interpolation=cv2.INTER_AREA)
    mask = np.array(Image.open(mask_path).convert("RGB"))
    mask = cv2.resize(mask, (256, 256), interpolation=cv2.INTER_AREA)
    ret, mask = cv2.threshold(mask, 193, 255, cv2.THRESH_BINARY)
    #kernel = np.ones((7, 7), np.uint8)
    #mask = cv2.dilate(mask, kernel, iterations=1)
    mask = mask / 255

    img1 = img1 * (1 - mask)
    mask = mask * 255
    img1 = img1 + mask
    img1 = Image.fromarray(np.uint8(img1))
    img1.save(output_image_path)
    mask = Image.fromarray(np.uint8(mask)).convert('L')
    mask.save(mask_path)

if __name__ == '__main__':
        img1_path = '/home/data/train/train_C/'
        image_list = os.listdir(img1_path)
        for image_name in image_list:
            fname, fext = image_name.split('.')
            print(fname)
            img1_path = '/home/data/train/train_C/'
            mask_path = '/home/data/train/train_B/'
            img1_path = os.path.join(img1_path, image_name)
            # mask_path = os.path.join(mask_path, 'mask_' + fname.zfill(5) + '.' + fext)
            mask_path = os.path.join(mask_path, image_name)
            two_image_join_by_mask(img1_path, mask_path,
                                   output_image_path='/home/data/train/train_A_1/{}'.format(image_name))

