from pathlib import Path

from natsort import natsorted

from qcardia.cardisort import (
    classify_sequence_dir,
    get_sequence_dirs,
    group_sequence_dirs,
    load_cardisort_model,
)
from qcardia.primary_series import (
    PERFUSION_RUN_KEYS,
    choose_with_llm,
    select_primary_series,
)
from qcardia.series import CineSeries, LGESeries, PerfusionSeries

CARDISORT_WANDB_RUN_PATH = Path.cwd() / "wandb" / "new_cardisort"
LGE_SEG_WANDB_RUN_PATH = Path.cwd() / "wandb" / "lge-seg"
CINE_SEG_WANDB_RUN_PATH = Path.cwd() / "wandb" / "cine-seg"
LAX_SEG_WANDB_RUN_PATH = Path.cwd() / "wandb" / "CINE_4CH"
PATH_TO_DATASET = Path.cwd() / "data"

patient_list = natsorted([f for f in PATH_TO_DATASET.iterdir() if f.is_dir()])

cardisort_model, cardisort_config = load_cardisort_model(CARDISORT_WANDB_RUN_PATH)

for patient in patient_list[:]:
    sequence_dirs = get_sequence_dirs(patient)

    # Directories are classified in groups (on Siemens, e.g. all series of a
    # perfusion run), and each directory of a group gets the group's label.
    sequence_classifications = {}
    for group in group_sequence_dirs(sequence_dirs):
        prediction = classify_sequence_dir(
            group, cardisort_model, cardisort_config, verbose=False
        )
        if prediction is None:
            continue
        for sequence_dir in group:
            sequence_classifications[sequence_dir] = prediction

    # Multiple directories can get the same series key (e.g. a low-res planning
    # cine alongside the real diagnostic SAX stack). A local LLM picks the primary
    # series from DICOM metadata, and the rest are dropped from downstream
    # processing. Perfusion and flow are selected by their own rules.
    choice = select_primary_series(sequence_classifications, choose_with_llm)
    # LA-conditioned cine models read the 4CH view alongside the short axis.
    cine_4ch = choice.choices.get("CINE_4CH")
    cine_4ch_dir = cine_4ch.primary if cine_4ch is not None else None

    if "CINE_SAX" in choice.choices:
        cine_dir = choice.choices["CINE_SAX"].primary
        cine_seq = CineSeries(cine_dir)
        cine_segmentation = cine_seq.predict_segmentation(
            CINE_SEG_WANDB_RUN_PATH,
            lax_dicom_dir=cine_4ch_dir,
            lax_model_path=LAX_SEG_WANDB_RUN_PATH,
        )
        cine_seq.save_predictions(Path(f"{cine_dir}_segmentation"))
        print(f"  {cine_dir} -> {cine_segmentation.shape}")

    # if "LGE_SAX" in choice.choices:
    #     lge_dir = choice.choices["LGE_SAX"].primary
    #     lge_seq = LGESeries(lge_dir)
    #     lge_segmentation = lge_seq.predict_segmentation(LGE_SEG_WANDB_RUN_PATH)
    #     lge_seq.save_predictions(Path(f"{lge_dir}_segmentation"))
    #     print(f"  {lge_dir} -> {lge_segmentation.shape}")

    # No perfusion models yet: load the runs only.
    for role, key in PERFUSION_RUN_KEYS.items():
        if key not in choice.choices:
            continue
        perf_dirs = choice.choices[key].dirs
        perf_seq = PerfusionSeries(perf_dirs)
        aif = perf_seq.get_aif_array()
        print(
            f"  {role}: {[d.name for d in perf_dirs]} -> "
            f"{perf_seq._get_array().shape}, AIF {None if aif is None else aif.shape}"
        )
