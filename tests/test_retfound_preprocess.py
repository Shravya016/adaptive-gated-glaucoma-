"""Independent arithmetic and full-frame geometry checks; synthetic images only."""
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from data.retfound_preprocess import (
    preprocess_retfound, RetFoundPreprocessConfig, RetFoundPreprocessError,
    to_nchw_tensor,
)


def restored(tensor):
    return tensor.numpy().transpose(1, 2, 0) * np.array([.229, .224, .225]) + np.array([.485, .456, .406])


class RetFoundPreprocessTests(unittest.TestCase):
    def test_shape_dtype_batch_and_no_grad(self):
        one = preprocess_retfound(Image.new('RGB', (31, 50), (30, 70, 100)))
        self.assertEqual(one.shape, (3, 224, 224))
        self.assertEqual(one.dtype, torch.float32)
        self.assertFalse(one.requires_grad)
        self.assertTrue(one.is_contiguous())
        self.assertEqual(torch.stack([one, one]).shape, (2, 3, 224, 224))
        self.assertTrue(torch.isfinite(one).all())

    def test_normalization_independent_channel_arithmetic(self):
        # No resizing or padding: known constant square, raw bytes 255,128,0.
        result = preprocess_retfound(Image.new('RGB', (224, 224), (255, 128, 0)))
        expected = [(1 - .485) / .229, (128 / 255 - .456) / .224, -.406 / .225]
        for c, value in enumerate(expected):
            np.testing.assert_allclose(result[c].numpy(), value, atol=3e-7, rtol=0)

    def test_rgb_bgr_explicit_and_noncontiguous(self):
        rgb = np.full((19, 24, 3), [190, 70, 15], dtype=np.uint8)
        before = rgb.copy()
        first = preprocess_retfound(rgb, color_order='RGB')
        second = preprocess_retfound(rgb[:, :, ::-1], color_order='BGR')
        self.assertTrue(torch.equal(first, second))
        np.testing.assert_array_equal(rgb, before)

    def test_path_pil_array_consistency_and_file_unchanged(self):
        with tempfile.TemporaryDirectory() as folder:
            for extension in ('png', 'jpg', 'bmp', 'tiff'):
                path = Path(folder) / ('rgb.' + extension)
                Image.new('RGB', (20, 30), (180, 70, 20)).save(path)
                before = path.read_bytes()
                with Image.open(path) as image:
                    expected = preprocess_retfound(image)
                    array_result = preprocess_retfound(np.asarray(image), color_order='RGB')
                self.assertTrue(torch.equal(preprocess_retfound(path), expected))
                self.assertTrue(torch.equal(preprocess_retfound(str(path)), array_result))
                self.assertEqual(before, path.read_bytes())

    def test_even_odd_portrait_landscape_padding_preserves_every_pixel(self):
        # Long side 224 eliminates interpolation. Entire image, including all
        # four differently coloured edge strips, must survive at exact offsets.
        for width, height, padding in [(224, 112, (0,56,0,56)), (112,224,(56,0,56,0)),
                                       (224,111,(0,56,0,57)), (111,224,(56,0,57,0)),
                                       (224,224,(0,0,0,0))]:
            with self.subTest(size=(width, height)):
                rgb = np.full((height,width,3), [40,60,80], dtype=np.uint8)
                rgb[0] = [255,0,0]
                rgb[-1] = [0,255,0]
                rgb[:,0] = [0,0,255]
                rgb[:,-1] = [255,255,255]
                result = preprocess_retfound(rgb, color_order='RGB', return_metadata=True)
                m = result.mapping
                self.assertEqual((m.pad_left,m.pad_top,m.pad_right,m.pad_bottom), padding)
                expected = np.zeros((224,224,3), dtype=np.uint8)
                expected[m.pad_top:m.pad_top+height,m.pad_left:m.pad_left+width] = rgb
                np.testing.assert_allclose(restored(result.image), expected / 255, atol=1e-7)

    def test_resize_is_bicubic_after_padding(self):
        # Independent Pillow operation on a hand-constructed 8x8 padded canvas.
        rgb = np.zeros((4,8,3), dtype=np.uint8)
        rgb[:, ::2] = 255
        canvas = np.zeros((8,8,3), dtype=np.uint8)
        canvas[2:6] = rgb
        reference = np.asarray(Image.fromarray(canvas).resize((224,224), Image.Resampling.BICUBIC))
        actual = restored(preprocess_retfound(rgb, color_order='RGB'))
        np.testing.assert_allclose(actual, reference / 255, atol=1e-7)
        bilinear = np.asarray(Image.fromarray(canvas).resize((224,224), Image.Resampling.BILINEAR))
        self.assertFalse(np.array_equal(reference, bilinear))

    def test_mapping_hand_calculation_and_original_boundaries(self):
        # 8x4 -> pad top=2 -> scale 28. (0,0) maps to (13.5,69.5).
        result = preprocess_retfound(Image.new('RGB',(8,4)), 'OD', return_metadata=True)
        m = result.mapping
        self.assertEqual(m.original_to_network(0,0), (13.5,69.5))
        self.assertEqual(m.network_to_original(13.5,69.5), (0,0))
        for point in [(0,0),(7,0),(0,3),(7,3)]:
            np.testing.assert_allclose(m.network_to_original(*m.original_to_network(*point)), point)
        self.assertEqual(result.clinical_laterality, 'OD')
        self.assertEqual(result.augmented_laterality, 'OD')

    def test_determinism_and_pil_not_mutated(self):
        image = Image.new('RGB',(23,41),(91,82,73))
        before = image.tobytes()
        self.assertTrue(torch.equal(preprocess_retfound(image),preprocess_retfound(image)))
        self.assertEqual(before,image.tobytes())

    def test_missing_and_corrupt_files(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'bad.png'
            with self.assertRaisesRegex(RetFoundPreprocessError,'does not exist'):
                preprocess_retfound(path)
            path.write_bytes(b'not an image')
            with self.assertRaisesRegex(RetFoundPreprocessError,'cannot decode'):
                preprocess_retfound(path)

    def test_grayscale_rgba_and_palette_pil_and_files_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            for mode in ('L','RGBA','P'):
                image = Image.new(mode,(4,4))
                with self.assertRaisesRegex(RetFoundPreprocessError,'RGB'):
                    preprocess_retfound(image)
                path = Path(folder)/(mode+'.png')
                image.save(path)
                with self.assertRaisesRegex(RetFoundPreprocessError,'RGB'):
                    preprocess_retfound(path)

    def test_invalid_shapes_and_empty_arrays(self):
        for shape in [(3,3),(3,3,1),(3,3,4),(1,3,3,3),(0,2,3),(2,0,3)]:
            with self.subTest(shape=shape), self.assertRaises(RetFoundPreprocessError):
                preprocess_retfound(np.zeros(shape,dtype=np.uint8),color_order='RGB')
        with self.assertRaises(RetFoundPreprocessError):
            preprocess_retfound(Image.new('RGB',(0,2)))

    def test_unsupported_dtype_nan_inf_and_double_normalization(self):
        for dtype in (np.float32,np.float64,np.int16,np.uint16,np.bool_,object):
            with self.subTest(dtype=dtype), self.assertRaisesRegex(RetFoundPreprocessError,'uint8'):
                preprocess_retfound(np.zeros((2,2,3),dtype=dtype),color_order='RGB')
        for value in (np.nan,np.inf,-np.inf,-1.,1.):
            with self.assertRaisesRegex(RetFoundPreprocessError,'uint8'):
                preprocess_retfound(np.full((2,2,3),value),color_order='RGB')

    def test_color_order_required_and_invalid_values(self):
        for value in (None,'rgb','XYZ',123):
            with self.assertRaisesRegex(RetFoundPreprocessError,'color_order'):
                preprocess_retfound(np.zeros((2,2,3),dtype=np.uint8),color_order=value)
        with self.assertRaisesRegex(RetFoundPreprocessError,'only for NumPy'):
            preprocess_retfound(Image.new('RGB',(2,2)),color_order='BGR')

    def test_unsupported_objects_settings_and_laterality(self):
        for value in (None,[],torch.zeros(3,224,224)):
            with self.assertRaises(RetFoundPreprocessError):
                preprocess_retfound(value)
        for kwargs in ({'size':512},{'mean':(0,0,0)},{'std':(1,1,1)}):
            with self.assertRaises(RetFoundPreprocessError):
                RetFoundPreprocessConfig(**kwargs)
        with self.assertRaises(RetFoundPreprocessError):
            preprocess_retfound(Image.new('RGB',(2,2)),clinical_laterality='left')

    def test_one_pixel_image_and_black_padding_normalization(self):
        result = preprocess_retfound(Image.new('RGB',(1,1)))
        for c, expected in enumerate([-.485/.229,-.456/.224,-.406/.225]):
            np.testing.assert_allclose(result[c].numpy(),expected,atol=3e-7,rtol=0)

    def test_legacy_conversion_helper_contract(self):
        image = np.zeros((224,224,3),dtype=np.float32)
        self.assertEqual(to_nchw_tensor(image).shape,(3,224,224))
        for bad in (image.astype(np.float64),image[:1],np.full_like(image,np.nan)):
            with self.assertRaises(RetFoundPreprocessError):
                to_nchw_tensor(bad)


if __name__ == '__main__':
    unittest.main()
