"""Reformat of the Cardisort dataset (DICOM and NPZ subjects) to NIfTI files.

The run module has the entry point, _reformat_cardisort, which reformats all subjects
and saves the dataset .csv file. The dicom and npz modules reformat one subject of
each format. The dicom module uses the general DICOM loading of reformat/utils.py, and
the npz module also checks the duplicate ScanIDs and groups the ScanIDs into series.
The shared module has the functions for both formats: the series labels from the
mapping file, the NIfTI save of a series and the rows of the dataset .csv file.

The package exports the entry point and the error that stops the reformat. Import the
other (private) functions from their module, e.g. cardisort.npz.
"""

__all__ = ["DuplicateScanIDError", "_reformat_cardisort"]

from qcardia_data.setup.reformat.cardisort.npz import DuplicateScanIDError
from qcardia_data.setup.reformat.cardisort.run import _reformat_cardisort
