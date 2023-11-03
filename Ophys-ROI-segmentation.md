## Overview

The Opyhs ROI Segmentation pipeline employs methods to improve the recall and precision of the suite2p sparsery segmentation algorithm. A denoising step is first added that improves the recall but leads poor precision. An ROI cell classifier takes human cell vs not cell labels to reduce false positives.
The output of the segmentation is a list of ROIs in json format that contains the x, y coordinate of the upper right corner of the bounding box, the width and height, and a mask matrix. The classifier outputs the probability an ROI is a cell, and a boolean classification value whether this probability passed a set threshold. 

An example processed dataset can be found on Isilon at `/allen/programs/mindscope/production/informatics/ophys_processing/specimen_1286077606/session_1306855381/experiment_1307046775/`

![ophys_segmentation](https://github.com/AllenInstitute/ophys_etl_pipelines/assets/10882060/fcf6056a-5e20-4da7-a269-42163897a00c)

## Denoising - Deep Interpolation

Deep Interpolation is an initial denoising step that improves recall with [suite2p segmentation](https://github.com/AllenInstitute/ophys_etl_pipelines/wiki/Ophys-Segmentation-Pipeline#suite2p-segmentation)
![image](https://github.com/AllenInstitute/ophys_etl_pipelines/assets/10882060/257631d4-7fbc-49c9-8000-ffdf6b921957)

***Green:** true positives*
***Red:** false positives*
***Cyan:** false negatives*

This deep learning based denoiser requires a two step training process. First, the model is trained on a large repository of movies (pretrained model is available). Next, the model is fine tuned on the movie to be denoised. Finally, the denoised movie is outputted from the model inference.

### Finetuning

*Run module*
```bash
python -m ophys_etl.modules.denoising.fine_tuning --input_json <path_to_input_json>
```

*View module input schema*

```bash
python -m ophys_etl.modules.denoising.fine_tuning --help
```

<details>
  <summary><b>Example Input JSON</b></summary>

  ```json
{
  "output_full_args": true,
  "test_generator_params": {
    "pre_post_omission": 0,
    "cache_data": false,
    "batch_size": 5,
    "name": "MovieJSONGenerator",
    "total_samples": -1,
    "post_frame": 30,
    "end_frame": -1,
    "randomize": true,
    "pre_frame": 30,
    "start_frame": 0,
    "gpu_cache_full": false,
    "movie_statistics_nbframes": -100,
    "data_path": "/allen/programs/mindscope/production/informatics/ophys_processing/specimen_1286077606/session_1306855381/experiment_1307046775/DENOISING_FINETUNING/2023-10-28_09-10-20-599878/val.json",
    "normalize_cache": true,
    "seed": 1234,
    "steps_per_epoch": -1
  },
  "input_json": "/allen/programs/mindscope/production/informatics/ophys_processing/specimen_1286077606/session_1306855381/experiment_1307046775/DENOISING_FINETUNING/2023-10-28_09-10-20-599878/DENOISING_FINETUNING_input.json",
  "run_uid": "1307046775",
  "log_level": "INFO",
  "finetuning_params": {
    "model_string": "",
    "cache_data": true,
    "multi_gpus": false,
    "nb_workers": 1,
    "output_dir": "/allen/programs/mindscope/production/informatics/ophys_processing/specimen_1286077606/session_1306855381/experiment_1307046775/DENOISING_FINETUNING/2023-10-28_09-10-20-599878",
    "model_source": {
      "local_path": "/allen/programs/mindscope/workgroups/surround/denoising_labeling_2022/ensemble_output/ensemble_ssf_model_even_smaller_validation_mean_squared_error-0120-0.9622.h5"
    },
    "name": "transfer_trainer",
    "caching_validation": false,
    "use_multiprocessing": false,
    "steps_per_epoch": 20,
    "loss": "mean_squared_error",
    "measure_baseline_loss": false,
    "nb_times_through_data": 1,
    "learning_rate": 0.0001,
    "verbose": 2,
    "period_save": 1,
    "apply_learning_decay": false,
    "epochs_drop": 5
  },
  "generator_params": {
    "pre_post_omission": 0,
    "cache_data": false,
    "batch_size": 5,
    "name": "MovieJSONGenerator",
    "total_samples": -1,
    "post_frame": 30,
    "end_frame": -1,
    "randomize": true,
    "pre_frame": 30,
    "start_frame": 0,
    "gpu_cache_full": false,
    "movie_statistics_nbframes": -100,
    "data_path": "/allen/programs/mindscope/production/informatics/ophys_processing/specimen_1286077606/session_1306855381/experiment_1307046775/DENOISING_FINETUNING/2023-10-28_09-10-20-599878/train.json",
    "normalize_cache": true,
    "seed": 1234,
    "steps_per_epoch": 20
  },
  "output_json": "/allen/programs/mindscope/production/informatics/ophys_processing/specimen_1286077606/session_1306855381/experiment_1307046775/DENOISING_FINETUNING/2023-10-28_09-10-20-599878/DENOISING_FINETUNING_output.json"
}
  ```
  
</details>

*Module outputs*
<details>
  <summary><b>Example output JSON</b></summary>

  ```json

### Inference

*Run module*

```bash
python -m ophys_etl.modules.denoising.inference --input_json <path_to_input_json>
```

*View module input schema*

```bash
python -m ophys_etl.modules.denoising.inference --help
```

<details>
  <summary><b>Example Input JSON</b></summary>

  ```json
{
  "generator_params": {
    "batch_size": 5,
    "name": "InferenceOphysGenerator",
    "start_frame": 0,
    "cache_data": true,
    "normalize_cache": false,
    "gpu_cache_full": false,
    "data_path": "/allen/programs/mindscope/production/informatics/ophys_processing/specimen_1286077606/session_1306855381/experiment_1307046775/MOTION_CORRECTION/2023-10-28_08-10-39-046840/1307046775_suite2p_motion_output.h5",
    "seed": 1234
  },
  "inference_params": {
    "model_source": {
      "local_path": "/allen/programs/mindscope/production/informatics/ophys_processing/specimen_1286077606/session_1306855381/experiment_1307046775/DENOISING_FINETUNING/2023-10-28_09-10-20-599878/1307046775_mean_squared_error_transfer_model.h5"
    },
    "rescale": true,
    "save_raw": false,
    "output_padding": true,
    "output_file": "/allen/programs/mindscope/production/informatics/ophys_processing/specimen_1286077606/session_1306855381/experiment_1307046775/DENOISING_INFERENCE/2023-10-28_11-10-16-834331/1307046775_denoised_video.h5",
    "steps_per_epoch": 0
  },
  "run_uid": "1307046775"
}
  ```
</details>

### Addendum

We forked the main repository to make several improvements to deepinterpolation with regard to logging and optimizations.

[Forked repo](https://github.com/AllenInstitute/deepinterpolation_ai_internal/tree/8fdfa16f8aa9aedd0da15dd3425bd31dba0f3d45)

[Main repo](https://github.com/AllenInstitute/deepinterpolation)

**Change log**  
- Performance optimizations
  - Cache input movie with MovieJSONGenerator
  - The data cache for the input movie is shared between the train and test generator objects instead of caching twice
  - 2D slicing with MovieJSONGenerator when generating a batch input instead of running through an inefficient for loop
- Separate logging of train and validation by Keras. This helps determine performance bottlenecks during training
- Bugfix with marshmallow schema validator
- Unpin argschema in requirements

## Suite2P Segmentation

### Segmentation

Segmentation is performed with [suite2p's sparsery module](https://suite2p.readthedocs.io/en/latest/api/suite2p.detection.html#suite2p.detection.sparsedetect.sparsery)

The `threshold_scaling` parameter was optimized ad hoc for the SSF datasets by lowering the threshold such that the recall was maximized but not lowered excessively to result in excessive false positives. This value may need to be optimized ad hoc for new datasets (such as mFISH learning). 

The defaults for all other parameters were used. 

The resultant ROIs are further postprocessed with the following:

1. filter by aspect ratio
   - `postprocess_args.aspect_ratio_threshold`
2. binarize masks from suite2p weights if it crosses an absolute threshold
   - `postprocess_args.abs_threshold` (optional), default to use the quantile defined by `binary quantile`
   - `postprocess_args.binary_quantile` (optional) (default=0.1)
3. reduce pixelation by performing binary closing followed by binary opening
4. format suite2p output to LIMS schema

#### Usage

*Run module*
```bash
python -m ophys_etl.modules.segment_postprocess --input_json <path_to_input_json>
```

*View module input schema*

```bash
python -m ophys_etl.modules.segment_postprocess --help
```

<details>
  <summary><b>Example Input JSON</b></summary>

  ```json
{
  "suite2p_args": {
    "h5py": "/allen/programs/mindscope/production/informatics/ophys_processing/specimen_1286077606/session_1306855381/experiment_1307046775/DENOISING_INFERENCE/2023-10-28_11-10-16-834331/1307046775_denoised_video.h5",
    "movie_frame_rate_hz": 9.48
  },
  "postprocess_args": {},
  "output_json": "/allen/programs/mindscope/production/informatics/ophys_processing/specimen_1286077606/session_1306855381/experiment_1307046775/SEGMENTATION/2023-10-28_13-10-13-009716/SEGMENTATION_output.json"
}
  ```

</details>

## ROI TP/FP Classifier

This step is to filter out false positives from the suite2p segmentation step.
Since suite2p's segmentation algorithm is optimized to be sensitive for high recall, there is an abundance of false positives.

![image](https://github.com/AllenInstitute/ophys_etl_pipelines/assets/10882060/3d0b2693-50c5-4ba9-b7e3-3f230a4e9a42)

### Overview of classifier

The classifier uses an ImageNet CNN to classify ROIs as TP or FP that's been trained on human labels as ground truth.
The ROIs are cropped and are processed to three representations, correlation projection, max projection, and mask. These are represented by the channels dimension of the CNN. 

![image](https://github.com/AllenInstitute/ophys_etl_pipelines/assets/10882060/7e222c3b-b1ae-4bd5-afba-467084238f1c)

These artifacts consist of thumbnail crops of each ROI and are generated with two separate modules, `generate_correlation_projection_graph` and `generate_thumbnails`

### Generate correlation projection graph

*Run module*

```bash
python -m ophys_etl.modulessegmentation.calculate_edges --input_json <path_to_input_json>
```

*View module input schema*

```bash
python -m ophys_etl.modules.segmentation.calculate_edges --help
```

<details>
  <summary><b>Example Input JSON</b></summary>

  ```json
{
  "video_path": "/allen/programs/mindscope/production/informatics/ophys_processing/specimen_1286077606/session_1306855381/experiment_1307046775/DENOISING_INFERENCE/2023-10-28_11-10-16-834331/1307046775_denoised_video.h5",
  "graph_output": "/allen/programs/mindscope/production/informatics/ophys_processing/specimen_1286077606/session_1306855381/experiment_1307046775/ROI_CLASSIFICATION_GENERATE_CORRELATION_PROJECTION_GRAPH/2023-10-28_16-10-13-144253/1307046775_correlation_graph.pkl",
  "attribute_name": "filtered_hnc_Gaussian",
  "neighborhood_radius": 7,
  "n_parallel_workers": 32
}
  ```
</details>

### Generate thumbnails

*Run module*

```bash
python -m ophys_etl.modules.segmentation.calculate_edges --input_json <path_to_input_json>
```

*View module input schema*

```bash
python -m ophys_etl.modules.segmentation.calculate_edges --help
```

<details>
  <summary><b>Example Input JSON</b></summary>

  ```json
{
  "video_path": "/allen/programs/mindscope/production/informatics/ophys_processing/specimen_1286077606/session_1306855381/experiment_1307046775/DENOISING_INFERENCE/2023-10-28_11-10-16-834331/1307046775_denoised_video.h5",
  "graph_output": "/allen/programs/mindscope/production/informatics/ophys_processing/specimen_1286077606/session_1306855381/experiment_1307046775/ROI_CLASSIFICATION_GENERATE_CORRELATION_PROJECTION_GRAPH/2023-10-28_16-10-13-144253/1307046775_correlation_graph.pkl",
  "attribute_name": "filtered_hnc_Gaussian",
  "neighborhood_radius": 7,
  "n_parallel_workers": 32
}
  ```
</details>

### Labeling App

### Training

### Inference

*Run module*

```bash
python -m ophys_etl.modules.classifier_inference --input_json <path_to_input_json>
```

*View module input schema*

```bash
python -m ophys_etl.modules.classifier_inference --help
```

<details>
  <summary><b>Example Input JSON (Truncated with 2 ROIs)</b></summary>

  ```json
[
  {
    "experiment_id": 1307046775,
    "roi_id": "163244",
    "channel_order": [
      "CORRELATION_PROJECTION",
      "MAX_PROJECTION",
      "MASK"
    ],
    "channel_path_map": {
      "CORRELATION_PROJECTION": "/allen/programs/mindscope/production/informatics/ophys_processing/specimen_1286077606/session_1306855381/experiment_1307046775/ROI_CLASSIFICATION_GENERATE_THUMBNAILS/2023-10-28_17-10-26-596409/thumbnails/correlation_1307046775_163244.png",
      "MAX_PROJECTION": "/allen/programs/mindscope/production/informatics/ophys_processing/specimen_1286077606/session_1306855381/experiment_1307046775/ROI_CLASSIFICATION_GENERATE_THUMBNAILS/2023-10-28_17-10-26-596409/thumbnails/max_1307046775_163244.png",
      "MASK": "/allen/programs/mindscope/production/informatics/ophys_processing/specimen_1286077606/session_1306855381/experiment_1307046775/ROI_CLASSIFICATION_GENERATE_THUMBNAILS/2023-10-28_17-10-26-596409/thumbnails/mask_1307046775_163244.png"
    },
    "label": null
  },
  {
    "experiment_id": 1307046775,
    "roi_id": "163358",
    "channel_order": [
      "CORRELATION_PROJECTION",
      "MAX_PROJECTION",
      "MASK"
    ],
    "channel_path_map": {
      "CORRELATION_PROJECTION": "/allen/programs/mindscope/production/informatics/ophys_processing/specimen_1286077606/session_1306855381/experiment_1307046775/ROI_CLASSIFICATION_GENERATE_THUMBNAILS/2023-10-28_17-10-26-596409/thumbnails/correlation_1307046775_163358.png",
      "MAX_PROJECTION": "/allen/programs/mindscope/production/informatics/ophys_processing/specimen_1286077606/session_1306855381/experiment_1307046775/ROI_CLASSIFICATION_GENERATE_THUMBNAILS/2023-10-28_17-10-26-596409/thumbnails/max_1307046775_163358.png",
      "MASK": "/allen/programs/mindscope/production/informatics/ophys_processing/specimen_1286077606/session_1306855381/experiment_1307046775/ROI_CLASSIFICATION_GENERATE_THUMBNAILS/2023-10-28_17-10-26-596409/thumbnails/mask_1307046775_163358.png"
    },
    "label": null
  }
]
  ```
</details>