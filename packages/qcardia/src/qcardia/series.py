"""
This module contains the BaseSeries class which is used for handling series of
DICOM images.

The BaseSeries class provides methods for loading DICOM data from a folder,
preprocessing the data, running a model on the data, and postprocessing the model
output. The model is specified by a path to a Weights & Biases run.

Classes:
    BaseSeries: A base class for handling sequences of DICOM images.
"""

from __future__ import annotations

import re
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import List

import cv2
import nibabel as nib
import numpy as np
import pydicom
import torch
import yaml
from natsort import natsorted
from qcardia_models.config import get_model_config
from qcardia_models.models import UNet2d
from scipy.ndimage import binary_fill_holes, distance_transform_edt
from skimage.measure import find_contours
from torch.nn import functional as F

import qcardia.utils as utils
from qcardia.analysis import landmark_points
from qcardia.disambiguate import is_phase_image
from qcardia.inference import (
    InferenceConfig,
    InferencePredictor,
    compute_la_vectors,
    load_model_from_config,
    resolve_lax_model_path,
)
from qcardia.inference.config_handler import unwrap_wandb_config
from qcardia.inference.context_builder import from_slice_major_layout, to_slice_major_layout


class BaseSeries:
    """
    A base class for handling series of DICOM images.

    This class provides methods for loading DICOM data from a folder, preprocessing the data,
    running a model on the data, and postprocessing the model output. The model is specified
    by a path to a Weights & Biases run.

    Attributes:
        folder (Path): The folder where the DICOM files are located.
        batch_size (int): The batch size to use when running the model.
        slice_data (dict): A dictionary where the keys are the slice numbers and the values
            are another dictionary containing the pixel array, slice position, and
            meta data for each slice.
        number_of_slices (int): The number of slices in the DICOM data.
        inference_dict (dict): A dictionary used to store various parameters and data needed
            for inference.
    """

    def __init__(self, folder: Path, batch_size: int = 50):
        self.folder = folder
        (
            self.slice_data,
            self.number_of_slices,
            self.number_of_temporal_positions,
            self.rows,
            self.columns,
        ) = self._load_data()
        self.inference_dict = {}
        self.batch_size = batch_size
        self.base_slice_num = 1
        self.mid_slice_num = 2
        self.apex_slice_num = 3
        self.rv_insertion_points = [[0, 0], [self.rows, 0]]
        self.lv_center_point = [[self.rows // 2, self.columns // 2]]
        self._la_vectors = None

    @property
    def la_vectors(self) -> torch.Tensor | None:
        """LA conditioning vectors computed by the last `predict_segmentation`
        call, or None if that model wasn't LA-conditioned (or hasn't run yet)."""
        return self._la_vectors

    def predict_segmentation(self, wandb_run_path: Path) -> np.ndarray:
        """
        Predict the segmentation for the DICOM data using the specified model.

        Args:
            wandb_run_path (Path): The path to the WandB run directory.

        Returns:
            np.ndarray: The predicted segmentation for the DICOM data.
        """
        self._segmentation_prediction, _ = self._run_model(wandb_run_path)
        return self._segmentation_prediction

    def save_predictions(self, output_path: Path, prediction: np.ndarray | None = None) -> None:
        """
        Saves the segmentation predictions to the specified path.

        Args:
            output_path (Path): The path to save the segmentation predictions.
            prediction (np.ndarray): The array to save. Defaults to the most recent
                segmentation prediction.
        """
        output_path.mkdir(parents=True, exist_ok=True)
        if prediction is None:
            prediction = self._segmentation_prediction

        seg_prediction = np.transpose(prediction).astype(np.uint8)[..., ::-1]
        if len(seg_prediction.shape) == 4:
            for i in range(seg_prediction.shape[-2]):
                seg_nib = nib.Nifti1Image(seg_prediction[..., i, :], np.eye(4))
                nib.save(seg_nib, output_path / f"segmentation_{i+1}.nii")
        else:
            seg_nib = nib.Nifti1Image(seg_prediction, np.eye(4))
            nib.save(seg_nib, output_path / "segmentation.nii")

    def _run_model(
        self,
        wandb_run_path: Path,
        image_type: str = "pixel",
        lax_dicom_dir: Path = None,
        lax_model_path: Path = None,
        withhold_la_conditioning: bool = False,
        *,
        keep_logits: bool = False,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """
        Runs the model inference on preprocessed slices.

        Args:
            wandb_run_path (Path): The path to the WandB run directory.
            image_type (str): Which cached array to segment ("pixel", "psir", ...).
            lax_dicom_dir (Path): Long-axis (4CH) DICOM directory, required by
                models trained with LA vector conditioning.
            lax_model_path (Path): Weights used to pre-segment the long-axis view.
                Defaults to the conditioned model's own `weights_path`.
            withhold_la_conditioning (bool): Run a conditioned model without its
                LA vectors on purpose, to measure how much they contribute.
                Without this, doing so by omission raises.
            keep_logits (bool): Also return the per-class logits. They are as large as
                the output has classes, so a caller that only needs hard labels, which
                is every segmentation caller, leaves them out.

        Returns:
            tuple[np.ndarray, np.ndarray | None]: The hard-labelled prediction in the
                original image space, and the per-class logits when asked for.
        """
        preprocessed_slices = self._preproccess_slices(
            self._get_array(image_type=image_type)
        )
        raw_config = self._get_config(wandb_run_path)
        config = InferenceConfig(raw_config)

        self.inference_dict["target_pixdim"] = torch.tensor(config.target_pixdim)
        self.inference_dict["target_size"] = torch.tensor(config.target_size)
        self.inference_dict["grid_sample_modes"] = [config.image_grid_sample_mode]
        self.inference_dict["nr_output_classes"] = config.nr_classes

        device = "cuda" if torch.cuda.is_available() else "cpu"
        the_model = load_model_from_config(raw_config, wandb_run_path, device=device)

        self.inference_dict["dimension_scale_factor"], rescaled_tensor = (
            self._rescale_tensor(preprocessed_slices)
        )
        standardised_tensor = utils.standardise(rescaled_tensor)

        # (Z, T, H, W) as actually loaded — _get_array may trim frames, so this is
        # the authoritative shape, not self.number_of_slices/_temporal_positions.
        n_slices, n_frames = (int(x) for x in self.inference_dict["original_shape"][:2])
        if config.needs_context():
            standardised_tensor = to_slice_major_layout(
                standardised_tensor, n_slices, n_frames
            )

        la_vectors = None
        self._la_vectors = None
        if config.la_vector_integration and not withhold_la_conditioning:
            if lax_dicom_dir is None:
                raise ValueError(
                    f"Model at {wandb_run_path} was trained with "
                    f"la_vector_integration='{config.la_vector_integration}' but no "
                    f"lax_dicom_dir was given. Pass the long-axis DICOM directory, or "
                    f"use a model without LA conditioning."
                )
            la_vectors = compute_la_vectors(
                sax_dicom_dir=self.folder,
                lax_dicom_dir=Path(lax_dicom_dir),
                lax_model_path=resolve_lax_model_path(
                    lax_model_path, raw_config, wandb_run_path
                ),
                n_samples=config.la_vector_dim,
                device=device,
            )
            self._la_vectors = la_vectors

        predictor = InferencePredictor(
            the_model, config, device=device, batch_size=self.batch_size
        )
        model_output = predictor.predict(standardised_tensor, la_vectors=la_vectors)

        if config.needs_context():
            model_output, _, _ = from_slice_major_layout(model_output)

        rescale_model_output = self._invert_rescale_tensor(model_output)
        model_prediction = torch.argmax(
            rescale_model_output, dim=1, keepdim=True
        ).float()

        return (
            self._postprocess_output(model_prediction),
            self._pad_to_original_shape(rescale_model_output) if keep_logits else None,
        )

    def _pad_to_original_shape(self, tensor: torch.Tensor) -> np.ndarray:
        """
        Places a (batch, nr_classes, source_height, source_width) tensor into a zero-padded
        array at the original, pre-border-stripped image shape, using the border offsets
        recorded during preprocessing. The batch is one entry per slice, or per slice and
        frame where the series has several.

        Args:
            tensor (torch.Tensor): Per-class model output at source resolution.

        Returns:
            np.ndarray: The tensor placed in the original image shape.
        """
        original_shape_output = np.zeros(
            (
                tensor.shape[0],
                tensor.shape[1],
                int(self.inference_dict["original_shape"][-2]),
                int(self.inference_dict["original_shape"][-1]),
            ),
            dtype=np.float32,
        )
        original_shape_output[
            ...,
            self.inference_dict["border_indices"][0] : self.inference_dict[
                "border_indices"
            ][1],
            self.inference_dict["border_indices"][2] : self.inference_dict[
                "border_indices"
            ][3],
        ] = tensor.numpy().astype(np.float32)

        return original_shape_output

    def _load_data(self):
        """
        Load DICOM data from a folder and extract relevant information.

        Returns:
            slices_dict (dict): A dictionary containing information for each slice.
                Each key represents a slice number, and the corresponding value is a dictionary
                with the following keys:
                    - "pixel_array": A list of pixel arrays for each image in the slice.
                    - "slice_position": The position of the slice.
                    - "meta_data": A list of meta data objects for each image in the slice.
            number_of_slices (int): The total number of slices.

        """

        files = self._dicom_files()

        all_dicom_data = []
        slice_position = []
        slice_orientation = []
        temporal_positions = []

        # Read DICOM files and extract relevant information
        for file in files:
            the_ds = pydicom.dcmread(file)

            if "PixelData" not in the_ds:
                continue

            all_dicom_data.append(the_ds)
            slice_position.append(the_ds.ImagePositionPatient)
            slice_orientation.append(the_ds.ImageOrientationPatient)

            # TemporalPositionIdentifier is absent in many cine exports. Within a
            # slice, InstanceNumber increases with time for both slice-major and
            # frame-major storage orders, and these values are only ever used as a
            # per-slice sort key below, so it is an exact substitute here.
            if int(getattr(the_ds, "NumberOfTemporalPositions", 0)) == 1:
                temporal_position = int(the_ds.InstanceNumber)
            elif hasattr(the_ds, "TemporalPositionIdentifier"):
                temporal_position = int(the_ds.TemporalPositionIdentifier)
            else:
                temporal_position = int(the_ds.InstanceNumber)
            temporal_positions.append(self._image_sort_key(the_ds, temporal_position))

        if not all_dicom_data:
            raise FileNotFoundError(f"No DICOM images with pixel data in {self.folder}")

        # Scout/localiser images occasionally share a folder with the acquisition.
        # They cannot be part of the same volume, and Rows/Columns below is taken
        # from the first dataset, so keep a single image size.
        all_shapes = [(ds.Rows, ds.Columns) for ds in all_dicom_data]
        if len(set(all_shapes)) > 1:
            dominant_shape = Counter(all_shapes).most_common(1)[0][0]
            n_dropped = sum(1 for s in all_shapes if s != dominant_shape)
            print(
                f"    Warning: mixed image sizes in {self.folder}; keeping "
                f"{dominant_shape[0]}x{dominant_shape[1]} and dropping {n_dropped} file(s)."
            )
            keep = [s == dominant_shape for s in all_shapes]
            all_dicom_data = [d for d, k in zip(all_dicom_data, keep) if k]
            slice_position = [p for p, k in zip(slice_position, keep) if k]
            slice_orientation = [o for o, k in zip(slice_orientation, keep) if k]
            temporal_positions = [t for t, k in zip(temporal_positions, keep) if k]

        # Gets unique positions from given positions and orientations.
        # assigns a slice index to each image based on its position.
        indices_of_slices, the_slice_positions = self._get_slices_from_positions(
            slice_position, slice_orientation
        )

        slices_dict = {}
        number_of_slices = len(the_slice_positions)
        number_of_temporal_positions = len(temporal_positions) // number_of_slices
        # for each slice store the pixel array, slice position, and meta data
        # order based on temporal position
        for i in range(number_of_slices):
            image_array = []
            list_of_meta_data = []
            slice_tmp_position = []
            for j, the_ds in enumerate(all_dicom_data):
                if indices_of_slices[j] == i:
                    image_array.append(the_ds.pixel_array)
                    list_of_meta_data.append(the_ds)
                    slice_tmp_position.append(temporal_positions[j])
            sorted_list_of_meta_data = [
                x
                for _, x in sorted(
                    zip(slice_tmp_position, list_of_meta_data), key=lambda pair: pair[0]
                )
            ]
            sorted_image_array = [
                x
                for _, x in sorted(
                    zip(slice_tmp_position, image_array), key=lambda pair: pair[0]
                )
            ]

            # store the list of meta data for each slice in a dict with the slice number as
            # the key, along with the pixel array and slice position
            slices_dict[f"slice{i+1:02}"] = {
                "pixel_array": sorted_image_array,
                "slice_position": the_slice_positions[i],
                "meta_data": sorted_list_of_meta_data,
            }

        return (
            slices_dict,
            number_of_slices,
            number_of_temporal_positions,
            all_dicom_data[0].Rows,
            all_dicom_data[0].Columns,
        )

    def _dicom_files(self) -> list[Path]:
        """The files `_load_data` reads: those in `self.folder`."""
        return self._folder_files(self.folder)

    @staticmethod
    def _folder_files(folder: Path) -> list[Path]:
        """
        The files in a folder, in natural order, without hidden files and
        DICOMDIR files.
        """
        return natsorted(
            [
                f
                for f in folder.iterdir()
                if (
                    f.is_file()
                    and not f.stem.startswith(".")
                    and "dicomdir" not in str(f).lower()
                )
            ]
        )

    def _image_sort_key(self, ds: pydicom.Dataset, temporal_position: int):
        """
        The key that orders the images of a slice in `_load_data`. By default,
        the temporal position.
        """
        return temporal_position

    def _get_slices_from_positions(
        self, positions: List[List[float]], orientations: List[List[float]]
    ):
        """
        Calculate slice index and unique positions based on given positions and orientations.

        Args:
            positions (list): List of positions.
            orientations (list): List of orientations.

        Returns:
            tuple: A tuple containing slice index and unique positions (both ndarray).
        """
        true_positions = []
        for i in range(len(positions)):
            true_positions.append(
                np.dot(
                    positions[i], np.cross(orientations[i][0:3], orientations[i][3:6])
                )
            )

        # find unique positions, these are the slices
        unique_positions = np.unique(true_positions)
        unique_positions = np.sort(unique_positions)[::-1]  # sort in descending order
        slice_index = np.zeros(len(true_positions))
        # give a slice index to each image based on its position
        for i in range(len(unique_positions)):
            slice_index[np.where(true_positions == unique_positions[i])] = i

        return slice_index, unique_positions

    def _preproccess_slices(self, pixel_array, motion_track=False):
        """
        Preprocesses the slices by performing various operations such as reshaping,
        border stripping, normalization, and conversion to tensors.

        Returns:
            torch.Tensor: The preprocessed pixel array without borders.
        """
        self.inference_dict["original_shape"] = torch.tensor(pixel_array.shape)
        if not motion_track:
            reshaped_pixel_array = self._reshape_array(pixel_array)
        else:
            reshaped_pixel_array = deepcopy(pixel_array)

        start0, stop0, start1, stop1, borderless_pixel_array = self._strip_borders(
            reshaped_pixel_array
        )
        self.inference_dict["border_indices"] = [
            start0,
            stop0,
            start1,
            stop1,
        ]
        borderless_pixel_array -= np.amin(borderless_pixel_array)
        borderless_pixel_tensor = torch.tensor(
            borderless_pixel_array.astype(np.float32)
        )
        self.inference_dict["source_shape"] = torch.tensor(
            borderless_pixel_array.shape[-2:], dtype=torch.float32
        )
        self.inference_dict["number_of_slices"] = reshaped_pixel_array.shape[0]
        self.inference_dict["pixdims"] = self._get_pixel_spacing()

        return borderless_pixel_tensor

    def _get_array(self, image_type="pixel"):
        """
        Get the pixel array for all slice/times.

        Shape depends on the number of slices/frames and the size of the pixel arrays.

        Returns:
            ndarray: The pixel array for all slices/times.
        """

        arrays = [
            self.slice_data[f"slice{i+1:02}"][f"{image_type}_array"]
            for i in range(self.number_of_slices)
        ]
        # Slices can end up with different frame counts (dropped or extra images);
        # np.asarray would then build a ragged object array that fails downstream.
        frame_counts = [len(a) for a in arrays]
        if len(set(frame_counts)) > 1:
            dominant_n = Counter(frame_counts).most_common(1)[0][0]
            print(
                f"    Warning: inconsistent frame counts across slices "
                f"{sorted(set(frame_counts))}; trimming to {dominant_n} frames."
            )
            arrays = [a[:dominant_n] for a in arrays if len(a) >= dominant_n]
        return np.asarray(arrays)

    def _reshape_array(self, pa: np.ndarray):
        """
        Reshape the pixel array to have all the times/slices in the
        batch dimension. With one channel.

        The pixel array is reshaped to have the following dimensions:
        (number_of_slices, 1, height, width).

        Returns:
            ndarray: The reshaped pixel array.
        """

        return pa.reshape(
            -1,
            1,
            pa.shape[-2],
            pa.shape[-1],
        )

    def _strip_borders(self, reshape_pa: np.ndarray):
        """
        Strip the borders from the pixel array.

        Returns:
            ndarray: The borderless pixel array.
        """
        summed_pixel_array = np.sum(reshape_pa, axis=(0, 1))
        borderless_idxs_0 = np.nonzero(np.any(summed_pixel_array, axis=1))[0]
        borderless_idxs_1 = np.nonzero(np.any(summed_pixel_array, axis=0))[0]

        start_idx_0, stop_idx_0 = borderless_idxs_0[0], borderless_idxs_0[-1] + 1
        start_idx_1, stop_idx_1 = borderless_idxs_1[0], borderless_idxs_1[-1] + 1

        return (
            start_idx_0,
            stop_idx_0,
            start_idx_1,
            stop_idx_1,
            reshape_pa[..., start_idx_0:stop_idx_0, start_idx_1:stop_idx_1],
        )

    def _get_config(self, wandb_run_path: Path):
        """
        Get the config file from the specified WandB run path.

        Args:
            wandb_run_path (Path): The path to the WandB run.

        Returns:
            dict: The configuration loaded from the specified path.
        """

        for config_path in (
            wandb_run_path / "config-copy.yaml",
            wandb_run_path / "config.yaml",
            wandb_run_path / "files" / "config-copy.yaml",
            wandb_run_path / "files" / "config.yaml",
        ):
            if config_path.exists():
                config = yaml.load(config_path.open(), Loader=yaml.FullLoader)
                # raises for the old layout; the file may be WandB-wrapped
                get_model_config(unwrap_wandb_config(config))
                return config
        raise FileNotFoundError(
            f"No config-copy.yaml or config.yaml found in {wandb_run_path}"
        )

    def _get_pixel_spacing(self):
        """
        Get the pixel spacing of the slice data.

        Returns:
            torch.Tensor: A tensor containing the pixel spacing values.
        """
        meta = self.slice_data["slice01"]["meta_data"][0]
        # SpacingBetweenSlices is the centre-to-centre distance, which is what a
        # voxel volume needs; SliceThickness is the acquired slab and differs from
        # it whenever there is a slice gap or overlap.
        slice_spacing = getattr(meta, "SpacingBetweenSlices", None)
        if slice_spacing is None:
            slice_spacing = meta.SliceThickness
        return torch.tensor(
            [
                float(meta.PixelSpacing[0]),
                float(meta.PixelSpacing[1]),
                float(slice_spacing),
            ],
            dtype=torch.float32,
        )

    def _rescale_tensor(self, pixel_tensor: torch.Tensor):
        """
        Rescales the input pixel tensor based on the inference dictionary.

        Args:
            pixel_tensor (torch.Tensor): The input pixel tensor.

        Returns:
            Tuple[float, torch.Tensor]: A tuple containing the dimension scale factor and the rescaled pixel tensor.
        """
        real_source_size = (
            self.inference_dict["pixdims"][:2] * self.inference_dict["source_shape"]
        )
        real_target_size = (
            self.inference_dict["target_pixdim"] * self.inference_dict["target_size"]
        )

        dimension_scale_factor = real_target_size / real_source_size
        scale_t = utils.t_2d_scale(dimension_scale_factor)

        grid_size = [
            self.inference_dict["number_of_slices"],
            1,
            int(self.inference_dict["target_size"][0]),
            int(self.inference_dict["target_size"][1]),
        ]
        grid = F.affine_grid(
            theta=torch.repeat_interleave(
                scale_t[:-1, :].unsqueeze(0),
                self.inference_dict["number_of_slices"],
                dim=0,
            ),
            size=grid_size,
            align_corners=False,
        )
        return dimension_scale_factor, F.grid_sample(
            pixel_tensor,
            grid,
            align_corners=False,
            mode=self.inference_dict["grid_sample_modes"][0],
            padding_mode="zeros",
        )

    def _forward_model(self, model: torch.nn.Module, tensor: torch.Tensor):
        """
        Forward the pixel array through the model.

        Args:
            model (torch.nn.Module): The model to use for inference.
            tensor (torch.Tensor): The pixel array to forward through the model.

        Returns:
            torch.Tensor: The output of the model.
        """
        model_output = torch.zeros(
            self.inference_dict["number_of_slices"],
            self.inference_dict["nr_output_classes"],
            tensor.shape[-2],
            tensor.shape[-1],
        )

        model.eval()
        with torch.no_grad():
            for i in range(
                0, self.inference_dict["number_of_slices"] // self.batch_size + 1
            ):
                model_output[i * self.batch_size : (i + 1) * self.batch_size] = model(
                    tensor[i * self.batch_size : (i + 1) * self.batch_size]
                )[0]

        return model_output

    def _invert_rescale_tensor(self, model_output: torch.Tensor, mode: str = "bicubic"):
        """
        Inverts the rescaling operation applied to the model output tensor.

        Args:
            model_output (torch.Tensor): The model output tensor.

        Returns:
            torch.Tensor: The inverted rescaled tensor.
        """
        inv_scale_t = utils.t_2d_scale(
            1 / self.inference_dict["dimension_scale_factor"]
        )

        inv_grid_size = [
            self.inference_dict["number_of_slices"],
            self.inference_dict["nr_output_classes"],
            int(self.inference_dict["source_shape"][0]),
            int(self.inference_dict["source_shape"][1]),
        ]
        grid = F.affine_grid(
            theta=torch.repeat_interleave(
                inv_scale_t[:-1, :].unsqueeze(0),
                self.inference_dict["number_of_slices"],
                dim=0,
            ),
            size=inv_grid_size,
            align_corners=False,
        )
        return F.grid_sample(
            model_output,
            grid,
            align_corners=False,
            mode=mode,
            padding_mode="border",
        )

    def _postprocess_output(self, tensor: torch.Tensor, motion_track=False):
        """
        Postprocesses the output tensor and returns the segmentation in the
        original shape.

        Args:
            tensor (torch.Tensor): The output tensor from the model.

        Returns:
            np.ndarray: The segmentation in the original shape.
        """

        if not motion_track:
            the_type = np.uint8
            original_shape_segmentation = np.zeros(
                (
                    self.inference_dict["number_of_slices"],
                    self.inference_dict["original_shape"][-2],
                    self.inference_dict["original_shape"][-1],
                ),
                dtype=the_type,
            )
        else:
            the_type = np.float32
            original_shape_segmentation = np.zeros(
                (
                    self.inference_dict["number_of_slices"],
                    2,
                    self.inference_dict["original_shape"][-2],
                    self.inference_dict["original_shape"][-1],
                ),
                dtype=the_type,
            )
        original_shape_segmentation[
            ...,
            self.inference_dict["border_indices"][0] : self.inference_dict[
                "border_indices"
            ][1],
            self.inference_dict["border_indices"][2] : self.inference_dict[
                "border_indices"
            ][3],
        ] = (
            tensor.squeeze().numpy().astype(the_type)
        )

        return original_shape_segmentation.reshape(
            self.inference_dict["original_shape"].tolist()
        )


class CineSeries(BaseSeries):

    def __init__(self, folder: Path, batch_size: int = 50):
        super().__init__(folder, batch_size)

    def predict_segmentation(
        self,
        wandb_run_path: Path,
        lax_dicom_dir: Path = None,
        lax_model_path: Path = None,
        withhold_la_conditioning: bool = False,
    ) -> np.ndarray:
        """
        Predict the segmentation for the DICOM data using the specified model.

        Args:
            wandb_run_path (Path): The path to the WandB run directory.
            lax_dicom_dir (Path): Long-axis (4CH) DICOM directory, required by
                models trained with LA vector conditioning.
            lax_model_path (Path): Weights used to pre-segment the long-axis view.
            withhold_la_conditioning (bool): Deliberately run a conditioned model
                without its LA vectors, to measure their contribution.

        Returns:
            np.ndarray: The predicted segmentation for the DICOM data.
        """
        self._segmentation_prediction, _ = self._run_model(
            wandb_run_path,
            lax_dicom_dir=lax_dicom_dir,
            lax_model_path=lax_model_path,
            withhold_la_conditioning=withhold_la_conditioning,
        )
        self._lv = 1.0 * (self._segmentation_prediction == 1)
        self._myo = 1.0 * (self._segmentation_prediction == 2)
        self._rv = 1.0 * (self._segmentation_prediction == 3)
        return self._segmentation_prediction

    def _compute_primary_slices(self):
        self.base_slice_num = 4
        self.mid_slice_num = 6
        self.apex_slice_num = 10

    def _forward_motion(self, model: torch.nn.Module, tensor: torch.Tensor):
        """
        Forward the pixel array through the model.

        Args:
            model (torch.nn.Module): The model to use for inference.
            tensor (torch.Tensor): The pixel array to forward through the model.

        Returns:
            torch.Tensor: The output of the model.
        """
        model_output = torch.zeros(
            self.inference_dict["number_of_slices"],
            self.inference_dict["nr_output_classes"],
            self.inference_dict["target_size"][0],
            self.inference_dict["target_size"][1],
        )

        model.eval()
        with torch.no_grad():
            for i in range(
                0, self.inference_dict["number_of_slices"] // self.batch_size + 1
            ):
                model_output[i * self.batch_size : (i + 1) * self.batch_size] = model(
                    tensor[i * self.batch_size : (i + 1) * self.batch_size]
                )[0]

        return model_output

    def _get_motion_array(self):
        """
        ...
        """

        # return np.asarray(
        #     [
        #         np.stack(
        #             (
        #                 self.slice_data[f"slice{i+1:02}"]["pixel_array"][0],
        #                 self.slice_data[f"slice{i+1:02}"]["pixel_array"][self.es_time],
        #             ),
        #             axis=0,
        #         )
        #         for i in [self.base_slice_num, self.mid_slice_num, self.apex_slice_num]
        #     ]
        # )
        tmp_array = np.asarray(
            [
                [
                    np.stack(
                        (
                            self.slice_data[f"slice{i+1:02}"]["pixel_array"][0],
                            self.slice_data[f"slice{i+1:02}"]["pixel_array"][t],
                        ),
                        axis=0,
                    )
                    for t in range(1, self.number_of_temporal_positions)
                ]
                for i in [self.base_slice_num, self.mid_slice_num, self.apex_slice_num]
            ]
        )

        return tmp_array.reshape(-1, 2, self.rows, self.columns)

    def _run_motion(self, wandb_run_path):
        preprocessed_slices = self._preproccess_slices(
            self._get_motion_array(), motion_track=True
        )
        config = self._get_config(wandb_run_path)
        self.inference_dict["target_pixdim"] = torch.tensor(
            config["data"]["target_pixdim"]
        )
        self.inference_dict["target_size"] = torch.tensor(config["data"]["target_size"])
        self.inference_dict["grid_sample_modes"] = [
            config["data"]["image_grid_sample_mode"]
        ]
        self.inference_dict["nr_output_classes"] = config["model"]["unet"]["nr_output_classes"]
        the_model = UNet2d(
            nr_input_channels=config["model"]["unet"]["nr_image_channels"],
            channels_list=config["model"]["unet"]["channels_list"],
            nr_output_classes=config["model"]["unet"]["nr_output_classes"],
            nr_output_scales=config["model"]["unet"]["nr_output_scales"],
        ).to("cpu")
        model_weights = torch.load(wandb_run_path / "files" / "last_model.pt")
        the_model.load_state_dict(model_weights)

        self.inference_dict["dimension_scale_factor"], rescaled_tensor = (
            self._rescale_tensor(preprocessed_slices)
        )
        standardised_tensor = utils.standardise(rescaled_tensor)

        model_output = self._forward_motion(the_model, standardised_tensor)
        rescale_model_output = self._invert_rescale_tensor(model_output)

        self._deformations = self._postprocess_output(
            rescale_model_output, motion_track=True
        )

    def motion_track(self, wandb_run_path: Path) -> np.ndarray:
        """
        Predict the segmentation for the DICOM data using the specified model.

        Args:
            wandb_run_path (Path): The path to the WandB run directory.

        Returns:
            np.ndarray: ...
        """
        self._compute_primary_slices()
        self._compute_marker_points()

        self._run_motion(wandb_run_path)
        return self._deformations

    def compute_volume_curve(self, structure="lv"):

        pixdim = self._get_pixel_spacing()
        scale_factor = 0.001 * pixdim[0] * pixdim[1] * pixdim[2]
        if structure == "lv":
            return np.sum(self._lv, axis=(0, 2, 3)) * scale_factor.numpy()
        elif structure == "rv":
            return np.sum(self._rv, axis=(0, 2, 3)) * scale_factor.numpy()
        elif structure == "myo":
            return np.sum(self._myo, axis=(0, 2, 3)) * scale_factor.numpy()
        else:
            raise ValueError(f"Unknown structure: {structure}, should be lv, rv or myo")

    def compute_ejection_fraction(self, curve):
        ed_vol = curve[0]
        self.es_time = np.argmin(curve)
        es_vol = curve[self.es_time]
        return (ed_vol - es_vol) / ed_vol

    def _compute_marker_points(self):
        self._lv_center_points = []
        self._rv_center_points = []
        self._rv_insertion_points = []
        for slice_num in [self.base_slice_num, self.mid_slice_num, self.apex_slice_num]:
            tmp_lv_center_pts = []
            tmp_rv_center_pts = []
            tmp_rv_insertion_pts = []
            for t in range(self._segmentation_prediction.shape[1]):
                the_myo = self._myo[slice_num, t]
                the_rv = self._rv[slice_num, t]
                the_lv = self._lv[slice_num, t]

                try:
                    tmp_lv_center_pts.append(
                        [
                            int(np.mean(np.where(the_lv > 0)[0])),
                            int(np.mean(np.where(the_lv > 0)[1])),
                        ]
                    )
                    tmp_rv_center_pts.append(
                        [
                            int(np.mean(np.where(the_rv > 0)[0])),
                            int(np.mean(np.where(the_rv > 0)[1])),
                        ]
                    )
                except:
                    tmp_lv_center_pts.append([0, 0])
                    tmp_rv_center_pts.append([0, 0])

                self._lv_center_points.append(tmp_lv_center_pts)
                self._rv_center_points.append(tmp_rv_center_pts)

                epi = the_lv + the_myo
                # Extract epicardial contour
                contours, _ = cv2.findContours(
                    cv2.inRange(epi, 1, 1), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE
                )
                try:
                    epi_contour = contours[0][:, 0, :]
                    septum = []
                    dilate_iter = 1
                    while len(septum) == 0 and dilate_iter < 6:
                        # Dilate the RV till it intersects with LV epicardium.
                        # Normally, this is fulfilled after just one iteration.
                        rv_dilate = cv2.dilate(
                            the_rv,
                            np.ones((3, 3), dtype=np.uint8),
                            iterations=dilate_iter,
                        )
                        dilate_iter += 1
                        for y, x in epi_contour:
                            if rv_dilate[x, y] == 1:
                                septum += [[x, y]]
                        tmp_rv_insertion_pts.append(
                            [
                                [septum[0][1], septum[0][0]],
                                [septum[-1][1], septum[-1][0]],
                            ]
                        )
                except:
                    tmp_rv_insertion_pts.append(
                        [
                            [0, 0],
                            [0, 0],
                        ]
                    )
            self._rv_insertion_points.append(tmp_rv_insertion_pts)

    def get_lv_center_points(self):
        """
        Find the left ventricular center points.
        Returns:
            List[int]: The x and y coordinates of the left ventricular center points.
        """

        return self._lv_center_points

    def get_rv_center_points(self):
        """
        Find the right ventricular center points.
        Returns:
            List[int]: The x and y coordinates of the right ventricular center points.
        """

        return self._rv_center_points

    def get_rv_insertion_points(self):
        """
        Find the right ventricular insertion point.

        Returns:
            List[int]: The x and y coordinates of the right ventricular insertion point.
        """

        return self._rv_insertion_points


class LGESeries(BaseSeries):
    """
    A late gadolinium enhancement series, with the magnitude and the PSIR image
    of each slice.

    - Philips stores the magnitude and the PSIR in one series.
    - Siemens stores them as two series (e.g. "_MAG" and "_PSIR") with the
      same ProtocolName. Pass both folders; their images are combined before
      they are split into slices, so each slice has both images.

    In each slice, the magnitude image comes first (`pixel_array[0]`), and the
    PSIR image is also in `psir_array`.

    Args:
        folders (Path | list[Path]): The folder of the series, or the folders
            of the series of one acquisition.
    """

    def __init__(self, folders: Path | list[Path], batch_size: int = 50):
        self.folders = [Path(folders)] if isinstance(folders, (str, Path)) else folders
        super().__init__(self.folders[0], batch_size)
        self._extract_psir()

    def _dicom_files(self) -> list[Path]:
        """The files of all folders, one folder after the other."""
        return [f for folder in self.folders for f in self._folder_files(folder)]

    def _image_sort_key(self, ds: pydicom.Dataset, temporal_position: int):
        """
        The temporal position, then the magnitude before other images. The two
        Siemens series give the images of a slice the same InstanceNumber.
        """
        image_type = [str(v).upper() for v in ds.get("ImageType", [])]
        is_magnitude = len(image_type) > 2 and image_type[2].startswith("M")
        return temporal_position, not is_magnitude

    def _compute_primary_slices(self):
        self.base_slice_num = 4
        self.mid_slice_num = 6
        self.apex_slice_num = 10

    def _extract_psir(self):
        for i in range(self.number_of_slices):
            for j in range(len(self.slice_data[f"slice{i+1:02}"]["pixel_array"])):
                if (
                    "m"
                    not in self.slice_data[f"slice{i+1:02}"]["meta_data"][j]
                    .ImageType[2][0]
                    .lower()
                ):
                    self.slice_data[f"slice{i+1:02}"]["psir_array"] = self.slice_data[
                        f"slice{i+1:02}"
                    ]["pixel_array"][j]

    def _rescale_image(self, image, dimension_scale_factor):

        scale_t = utils.t_2d_scale(dimension_scale_factor)
        grid_size = [
            1,
            1,
            int(self.inference_dict["target_size"][0]),
            int(self.inference_dict["target_size"][1]),
        ]

        grid = F.affine_grid(
            theta=torch.repeat_interleave(
                scale_t[:-1, :].unsqueeze(0),
                1,
                dim=0,
            ),
            size=grid_size,
            align_corners=False,
        )
        return F.grid_sample(
            image,
            grid,
            align_corners=False,
            mode="nearest",
            padding_mode="border",
        )[0, 0, ...]

    def _find_landmark(self, quadrant_image):

        pred_r = (quadrant_image == 1) + (quadrant_image == 2)
        pred_r = binary_fill_holes(pred_r)
        distance_r = distance_transform_edt(pred_r)
        distance_r[distance_r != 1] = 0

        pred_l = (quadrant_image == 2) + (quadrant_image == 3)
        pred_l = binary_fill_holes(pred_l)
        distance_l = distance_transform_edt(pred_l)
        distance_l[distance_l != 1] = 0

        # Find the intersection of the two lines to find the center of the label
        list_l = np.where(distance_l == 1)
        list_r = np.where(distance_r == 1)

        skip_l = int(len(list_l[0]) / 5)
        skip_r = int(len(list_r[0]) / 5)

        b_l = 1
        b_r = -1
        a_l = np.mean(list_l[0][skip_l:-skip_l]) - b_l * np.mean(
            list_l[1][skip_l:-skip_l]
        )
        a_r = np.mean(list_r[0][skip_r:-skip_r]) - b_r * np.mean(
            list_r[1][skip_r:-skip_r]
        )

        inter_r = int((a_l - a_r) / (b_r - b_l))
        inter_c = int(a_l + b_l * inter_r)

        return [inter_r, inter_c]

    def _run_crop_model(
        self, wandb_run_path: Path, center_image: np.ndarray, image_type: str = "pixel"
    ) -> None:
        """
        Runs the model inference on preprocessed slices.

        This method loads the model weights, preprocesses the input data, runs the model and
        postprocesses the output.

        Args:
            wandb_run_path (Path): The path to the WandB run directory.
        """
        preprocessed_slices = self._preproccess_slices(
            self._get_array(image_type=image_type)
        )

        preprocessed_center_image = center_image[
            self.inference_dict["border_indices"][0] : self.inference_dict[
                "border_indices"
            ][1],
            self.inference_dict["border_indices"][2] : self.inference_dict[
                "border_indices"
            ][3],
        ]
        config = self._get_config(wandb_run_path)

        # Load the model weights
        self.inference_dict["target_pixdim"] = torch.tensor(
            config["data"]["target_pixdim"]
        )
        self.inference_dict["target_size"] = torch.tensor(config["data"]["target_size"])
        self.inference_dict["original_target_size"] = torch.tensor(
            config["data"]["target_size"]
        )
        self.inference_dict["grid_sample_modes"] = [
            config["data"]["image_grid_sample_mode"]
        ]
        self.inference_dict["nr_output_classes"] = config["model"]["unet"]["nr_output_classes"]
        the_model = UNet2d(
            nr_input_channels=config["model"]["unet"]["nr_image_channels"],
            channels_list=config["model"]["unet"]["channels_list"],
            nr_output_classes=config["model"]["unet"]["nr_output_classes"],
            nr_output_scales=config["model"]["unet"]["nr_output_scales"],
        ).to("cpu")
        model_weights = torch.load(wandb_run_path / "files" / "last_model.pt")
        the_model.load_state_dict(model_weights)

        self.inference_dict["target_size"] = torch.tensor([480, 480]).to(torch.int32)

        # Preprocess the input data
        self.inference_dict["dimension_scale_factor"], rescaled_tensor = (
            self._rescale_tensor(preprocessed_slices)
        )

        rescale_center_image = self._rescale_image(
            torch.Tensor(preprocessed_center_image[np.newaxis, np.newaxis, ...]),
            self.inference_dict["dimension_scale_factor"],
        )
        center_point = self._find_landmark(rescale_center_image)

        standardised_tensor = utils.standardise(rescaled_tensor)
        # Crop the input data
        standardised_tensor = standardised_tensor[
            :,
            :,
            center_point[1]
            - self.inference_dict["original_target_size"][0] // 2 : center_point[1]
            + self.inference_dict["original_target_size"][0] // 2,
            center_point[0]
            - self.inference_dict["original_target_size"][1] // 2 : center_point[0]
            + self.inference_dict["original_target_size"][1] // 2,
        ]

        # Run the model
        model_output = self._forward_model(the_model, standardised_tensor)

        model_prediction = torch.argmax(model_output, dim=1, keepdim=True).float()

        full_size_prediction = torch.zeros(
            self.inference_dict["number_of_slices"],
            1,
            self.inference_dict["target_size"][0],
            self.inference_dict["target_size"][1],
        )

        full_size_prediction[
            :,
            :,
            center_point[1]
            - self.inference_dict["original_target_size"][0] // 2 : center_point[1]
            + self.inference_dict["original_target_size"][0] // 2,
            center_point[0]
            - self.inference_dict["original_target_size"][1] // 2 : center_point[0]
            + self.inference_dict["original_target_size"][1] // 2,
        ] = model_prediction

        # Postprocess the output
        rescale_model_prediction = self._invert_rescale_tensor(
            full_size_prediction, mode="nearest"
        )

        self._segmentation_prediction = self._postprocess_output(
            rescale_model_prediction
        )

    def predict_segmentation(
        self, wandb_run_path: Path, center_image: np.ndarray = None
    ) -> np.ndarray:
        """
        Predict the segmentation for the DICOM data using the specified model.

        Args:
            wandb_run_path (Path): The path to the WandB run directory.

        Returns:
            np.ndarray: The predicted segmentation for the DICOM data.
        """
        if center_image is not None:
            self._run_crop_model(wandb_run_path, center_image, image_type="psir")
        else:
            self._segmentation_prediction, _ = self._run_model(
                wandb_run_path, image_type="psir"
            )

        return self._segmentation_prediction

    def predict_rv_insertion_points(self, wandb_run_path: Path) -> None:
        """
        Run the RV insertion point model. Its output is held apart from the segmentation
        prediction so that it can sit alongside a scar segmentation already predicted on
        this instance.

        Args:
            wandb_run_path (Path): The path to the WandB run directory.
        """
        self._rv_insertion_prediction, self._rv_insertion_logits = self._run_model(
            wandb_run_path, image_type="psir", keep_logits=True
        )

    def get_rv_insertion_points(self) -> list[list[list[float] | None]]:
        """
        One landmark per slice for each foreground class of the most recent
        `predict_rv_insertion_points` call. The classes keep the order the model was
        trained with: each marks a point rather than a region.

        Returns:
            list: One entry per slice, each holding a [row, col] pixel coordinate per class,
                or None for a class the model did not predict in that slice.
        """
        return landmark_points(self._rv_insertion_prediction, self._rv_insertion_logits)

    def save_rv_insertion_points(self, output_path: Path, points: list | None = None) -> None:
        """
        Save the landmark points as a sparse label volume, each landmark marked at a single
        voxel by its class index, in the same image space as the segmentation prediction.

        Args:
            output_path (Path): The path to save the landmark points to.
            points (list): Points as returned by `get_rv_insertion_points`. Defaults to
                computing them afresh.

        Raises:
            ValueError: Two landmarks round onto one voxel. The volume holds one class
                per voxel, so saving would lose one of them without a trace.
                `get_rv_insertion_points` keeps every point, at sub-pixel precision.
        """
        if points is None:
            points = self.get_rv_insertion_points()

        points_array = np.zeros_like(self._rv_insertion_prediction)
        for slice_index, slice_points in enumerate(points):
            for class_index, point in enumerate(slice_points, start=1):
                if point is None:
                    continue
                row, col = round(point[0]), round(point[1])
                # A voxel holds one class, so two landmarks that round together would
                # overwrite each other and leave no sign of it in the saved volume.
                occupant = int(points_array[slice_index, row, col])
                if occupant:
                    raise ValueError(
                        f"Landmarks {occupant} and {class_index} of slice "
                        f"{slice_index + 1} in {self.folder} both round to "
                        f"({row}, {col}). A sparse label volume holds one class per "
                        f"voxel, so one of them would be lost. Use "
                        f"get_rv_insertion_points for the sub-pixel positions."
                    )
                points_array[slice_index, row, col] = class_index

        self.save_predictions(output_path, points_array)


class PerfusionSeries(BaseSeries):
    """
    A first-pass perfusion series (one stress or rest acquisition).

    The arterial input function (AIF) images of a dual-sequence acquisition are
    kept apart from the myocardial slices, in `aif_data`:

    - Philips stores the AIF slice in the same series, at or near the location
      of the basal slice but with a different acquisition (slice spacing, and
      sometimes phase-encoding direction). It is found and moved out of
      `slice_data`.
    - Siemens stores each slice, and the low-resolution AIF, as a separate
      series. Pass all the folders of the acquisition; their slices are
      combined, and the AIF slice is found in the same way. Only the frames
      of the heartbeats in which every slice and the AIF have a frame are kept
      (see `_match_frames_by_heartbeat`). This drops the proton-density frames
      of the myocardial slices, which have no AIF frame.

    With a single folder (Philips), all frames are kept, including the
    proton-density and baseline frames.

    Args:
        folders (Path | list[Path]): The folder of the acquisition, or the
            folders of its series (see `select_perfusion_series`).
    """

    def __init__(self, folders: Path | list[Path], batch_size: int = 50):
        self.folders = [Path(folders)] if isinstance(folders, (str, Path)) else folders
        super().__init__(self.folders[0], batch_size)
        self.aif_data = self._extract_aif_slice()

    def _load_data(self):
        """
        Load each folder as a BaseSeries and combine their slices, ordered by
        slice position as in `BaseSeries._get_slices_from_positions`.
        """
        if len(self.folders) == 1:
            return super()._load_data()

        series = [BaseSeries(folder) for folder in self.folders]
        all_slices = sorted(
            (data for s in series for data in s.slice_data.values()),
            key=lambda data: data["slice_position"],
            reverse=True,
        )
        all_slices = self._match_frames_by_heartbeat(all_slices)
        slices_dict = {f"slice{i+1:02}": data for i, data in enumerate(all_slices)}
        # The image size of the myocardial slices, which outnumber the AIF slice.
        rows, columns = Counter(
            (data["meta_data"][0].Rows, data["meta_data"][0].Columns)
            for data in all_slices
        ).most_common(1)[0][0]
        n_frames = len(all_slices[0]["pixel_array"])
        return slices_dict, len(all_slices), n_frames, rows, columns

    def _match_frames_by_heartbeat(self, slices: list[dict]) -> list[dict]:
        """
        Keep only the frames of the heartbeats in which every slice has a frame.

        The heartbeat of a frame is its R-wave time: AcquisitionTime minus
        TriggerTime. Frames of two slices are in the same heartbeat if each is
        the other's nearest frame in R-wave time. The slice with the fewest
        frames (on Siemens, the AIF) is the reference.

        Args:
            slices (list[dict]): `slice_data` values, one per slice.

        Returns:
            list[dict]: The slices, each with the same number of frames.
        """

        def r_wave_times(data: dict) -> np.ndarray:
            return np.array(
                [
                    self._dicom_time_to_seconds(meta.AcquisitionTime)
                    - float(getattr(meta, "TriggerTime", 0.0)) / 1000
                    for meta in data["meta_data"]
                ]
            )

        times = [r_wave_times(data) for data in slices]
        reference = times[int(np.argmin([len(t) for t in times]))]

        # matches[i][j]: the frame of slice i in the heartbeat of reference frame j.
        matches = []
        keep = np.ones(len(reference), dtype=bool)
        for t in times:
            distances = np.abs(t[:, None] - reference[None, :])
            nearest_frame = distances.argmin(axis=0)
            nearest_reference = distances.argmin(axis=1)
            keep &= nearest_reference[nearest_frame] == np.arange(len(reference))
            matches.append(nearest_frame)

        n_dropped = sorted({len(t) - int(keep.sum()) for t in times})
        if n_dropped != [0]:
            print(
                f"    {self.folder.parent.name}: kept {int(keep.sum())} frames that "
                f"every slice has; dropped {n_dropped} frame(s) per slice."
            )
        return [
            {
                **data,
                "pixel_array": [data["pixel_array"][i] for i in frames[keep]],
                "meta_data": [data["meta_data"][i] for i in frames[keep]],
            }
            for data, frames in zip(slices, matches)
        ]

    @staticmethod
    def _acquisition_signature(meta) -> tuple:
        return (
            int(meta.Rows),
            int(meta.Columns),
            tuple(float(x) for x in meta.PixelSpacing),
            # The Philips AIF slice often has the same phase encoding and
            # matrix as the myocardial slices, but its own slice spacing.
            str(getattr(meta, "SpacingBetweenSlices", "")),
            str(getattr(meta, "InPlanePhaseEncodingDirection", "")),
            tuple(getattr(meta, "AcquisitionMatrix", ())),
        )

    def _extract_aif_slice(self) -> dict | None:
        """
        Move the slice whose acquisition differs from all other slices out of
        `slice_data` and return it. Returns None if there is no such slice.
        """
        keys = list(self.slice_data)
        signatures = [
            self._acquisition_signature(self.slice_data[k]["meta_data"][0])
            for k in keys
        ]
        counts = Counter(signatures)
        if len(keys) < 3 or len(counts) != 2 or min(counts.values()) != 1:
            if len(counts) > 1:
                print(
                    f"    Warning: slices in {self.folder} have {len(counts)} "
                    f"different acquisitions; no AIF slice extracted."
                )
            return None

        aif_signature = min(counts, key=counts.get)
        aif_key = keys[signatures.index(aif_signature)]
        aif_data = self.slice_data[aif_key]
        myocardial_slices = [self.slice_data[k] for k in keys if k != aif_key]
        self.slice_data = {
            f"slice{i+1:02}": data for i, data in enumerate(myocardial_slices)
        }
        self.number_of_slices = len(myocardial_slices)
        return aif_data

    @staticmethod
    def _dicom_time_to_seconds(dicom_time) -> float:
        """Convert a DICOM TM value (HHMMSS.FFFFFF) to seconds after midnight."""
        dicom_time = str(dicom_time)
        return (
            3600 * int(dicom_time[0:2])
            + 60 * int(dicom_time[2:4])
            + float(dicom_time[4:])
        )

    def _get_slice_times(self, slice_data: dict) -> np.ndarray:
        """
        The time of each frame of a slice, in seconds after its first frame.
        Siemens gives one ContentTime for all frames, so AcquisitionTime is used,
        and ContentTime only when AcquisitionTime does not change.
        """
        for tag in ("AcquisitionTime", "ContentTime"):
            values = [getattr(meta, tag, None) for meta in slice_data["meta_data"]]
            if None in values or len(set(values)) == 1:
                continue
            times = np.array([self._dicom_time_to_seconds(v) for v in values])
            # A scan that continues past midnight starts again at zero.
            return np.mod(times - times[0], 24 * 3600)
        raise ValueError(f"No frame times in {self.folder}")

    def get_times(self) -> np.ndarray:
        """
        Get the time of each frame of the myocardial slices.

        Returns:
            np.ndarray: The times in seconds after the first frame of each
                slice, shape (Z, T).
        """
        return np.asarray(
            [self._get_slice_times(data) for data in self.slice_data.values()]
        )

    def get_aif_times(self) -> np.ndarray | None:
        """
        Get the time of each frame of the AIF slice.

        Returns:
            np.ndarray: The times in seconds after the first AIF frame, shape (T,),
                or None if there is no AIF slice.
        """
        if self.aif_data is None:
            return None
        return self._get_slice_times(self.aif_data)

    def get_aif_array(self) -> np.ndarray | None:
        """
        Get the images of the AIF slice.

        Returns:
            np.ndarray: The AIF images, shape (T, H, W), or None if there is no
                AIF slice.
        """
        if self.aif_data is None:
            return None
        return np.asarray(self.aif_data["pixel_array"])


class FlowSeries(BaseSeries):
    """
    A 2D phase-contrast flow acquisition: one slice, with a magnitude and a
    through-plane velocity image for each frame of the heart cycle.

    - Philips stores one series with the magnitude (ImageType `M_FFE`), a
      modulus (`M_PCA`, not used) and the phase, which the Real World Value
      Mapping maps to cm/s.
    - Siemens stores a reference (`M`), a modulus (`MAG`, not used) and a phase
      (`P`) series. The VENC is in the sequence name (`*fl2d1_v150in` is
      150 cm/s), and the phase maps -VENC..+VENC over the stored range.

    `slice_data` holds the magnitude images, so they load like a cine;
    `velocity_data` holds the velocities in cm/s, in the same frame order. The
    sign is as the scanner stores it.

    Args:
        folders (Path | list[Path]): The folder of the acquisition, or the
            folders of its series (see `select_flow_series`).
    """

    _MAGNITUDE_TYPES = ("M_FFE", "M")  # Philips, Siemens

    def __init__(self, folders: Path | list[Path], batch_size: int = 50):
        self.folders = [Path(folders)] if isinstance(folders, (str, Path)) else folders
        super().__init__(self.folders[0], batch_size)

    @staticmethod
    def _image_kind(ds) -> str | None:
        """"phase", a magnitude type from _MAGNITUDE_TYPES, or None."""
        if is_phase_image(ds):
            return "phase"
        image_type = [str(v).upper() for v in ds.get("ImageType", [])]
        return next((t for t in FlowSeries._MAGNITUDE_TYPES if t in image_type[2:3]), None)

    @staticmethod
    def _venc(ds) -> float | None:
        """The velocity encoding in cm/s, or None if it cannot be read."""
        philips = ds.get((0x2001, 0x101A))  # PC Velocity, one value per direction
        if philips is not None:
            return float(max(abs(float(v)) for v in philips.value))
        match = re.search(r"_v(\d+)", str(ds.get("SequenceName", "")))
        return float(match.group(1)) if match else None

    @staticmethod
    def _velocity(ds, venc: float) -> np.ndarray:
        """The phase image of ds in cm/s."""
        pixels = ds.pixel_array.astype(np.float32)
        for item in ds.get("RealWorldValueMappingSequence", []):  # Philips
            units = item.get("MeasurementUnitsCodeSequence")
            if units and str(units[0].get("CodeValue", "")).lower() == "cm/s":
                return pixels * float(item.RealWorldValueSlope) + float(item.RealWorldValueIntercept)
        # Siemens: rescaled, the phase spans -2^BitsStored..+2^BitsStored.
        rescaled = pixels * float(ds.RescaleSlope) + float(ds.RescaleIntercept)
        return rescaled / 2 ** int(ds.BitsStored) * venc

    def _load_data(self):
        """
        Read the images of all folders, split them into magnitude and phase,
        and order both by trigger time. An image that is in two folders (a
        series exported twice) is read once.
        """
        images = {}
        seen = set()
        for folder in self.folders:
            for f in natsorted(folder.iterdir()):
                if not f.is_file() or f.stem.startswith(".") or "dicomdir" in str(f).lower():
                    continue
                ds = pydicom.dcmread(f)
                uid = ds.get("SOPInstanceUID")
                if uid is not None and uid in seen:
                    continue
                seen.add(uid)
                kind = self._image_kind(ds) if "PixelData" in ds else None
                if kind is not None:
                    images.setdefault(kind, []).append(ds)

        magnitude_type = next((t for t in self._MAGNITUDE_TYPES if t in images), None)
        if "phase" not in images or magnitude_type is None:
            raise ValueError(
                f"No phase and magnitude images in {self.folders}; found {sorted(images)}"
            )
        phase = sorted(images["phase"], key=lambda ds: float(ds.TriggerTime))
        magnitude = sorted(images[magnitude_type], key=lambda ds: float(ds.TriggerTime))
        if len(phase) != len(magnitude):
            raise ValueError(
                f"Flow series in {self.folders} have {len(magnitude)} magnitude and "
                f"{len(phase)} phase images"
            )

        self.venc = self._venc(phase[0])
        if self.venc is None:
            raise ValueError(f"No velocity encoding found in {self.folders}")
        self.velocity_data = {
            "velocity_array": [self._velocity(ds, self.venc) for ds in phase],
            "meta_data": phase,
        }
        _, positions = self._get_slices_from_positions(
            [magnitude[0].ImagePositionPatient], [magnitude[0].ImageOrientationPatient]
        )
        slices_dict = {
            "slice01": {
                "pixel_array": [ds.pixel_array for ds in magnitude],
                "slice_position": positions[0],
                "meta_data": magnitude,
            }
        }
        return slices_dict, 1, len(magnitude), magnitude[0].Rows, magnitude[0].Columns

    def get_times(self) -> np.ndarray:
        """
        Get the time of each frame in the heart cycle.

        Returns:
            np.ndarray: The trigger times in seconds, shape (T,).
        """
        return np.asarray([float(ds.TriggerTime) for ds in self.slice_data["slice01"]["meta_data"]]) / 1000

    def get_velocity_array(self) -> np.ndarray:
        """
        Get the through-plane velocities.

        Returns:
            np.ndarray: The velocities in cm/s, shape (T, H, W).
        """
        return np.asarray(self.velocity_data["velocity_array"])

    def get_magnitude_array(self) -> np.ndarray:
        """
        Get the magnitude images.

        Returns:
            np.ndarray: The magnitude images, shape (T, H, W).
        """
        return np.asarray(self.slice_data["slice01"]["pixel_array"])
