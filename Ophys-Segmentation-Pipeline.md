# Ophys Segmentation Workflow

TODO: Add flowchart of segmentation steps with table of params for each module  
Denoising (fine tuning -> inference) -> segmentation and postprocess -> ROI TP/FP Classifier (generate artifacts -> labeling -> training -> inference)
## Denoising - Deep Interpolation

Deep Interpolation is an initial denoising step that reduces the false negatives when using Suite2P segmentation

![image](https://github.com/AllenInstitute/ophys_etl_pipelines/assets/10882060/1d076f0a-6e1b-43d3-a5c3-e64f4cb42c35)
***Green:** true positives*
***Red:** false positives*
***Cyan:** false negatives*

This deep learning based denoiser requires a two step training process. First, the model is trained on a large repository of movies (pretrained model is available). Next, the model is fine tuned on the movie to be denoised. Finally, the denoised movie is outputted from the model inference.

### Finetuning

#### Usage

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

### Inference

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

We forked the main repository to make several improvements to deepinterpolation with regards to logging and optimizations.

[Forked deepinterpolation repository](https://github.com/AllenInstitute/deepinterpolation_ai_internal/tree/8fdfa16f8aa9aedd0da15dd3425bd31dba0f3d45)

[Main repository](https://github.com/AllenInstitute/deepinterpolation)

**Change log (between forked and main)**  
- Performance optimizations
  - Cache input movie with MovieJSONGenerator
  - The data cache for the input movie is shared between the train and test generator objects instead of caching twice
  - 2D slicing when generating batch input instead of running through an inefficient for loop
- Separate logging of train and validation by keras. This helps determine performance bottlenecks during training
- Bugfix with marshmallow schema validator
- Unpin argschema in requirements

## Suite2P Segmentation

### Segmentation

Segmentation is a heuristic based method that comprises of:

1. high pass filtering
   - `suite2p_args.high_pass` (default=100) size in pixels of the size of a Butterworth filter used for high pass
2. thresholding
   - `suite2p_args.threshold_scaling` (default=0.75)
3. distance transform
4. watershed

The resultant ROIs are further postprocessed with the following:

1. filter by aspect ratio
   - `postprocess_args.aspect_ratio_threshold`
2. binarize masks from suite2p weights if it crosses an absolute threshold
   - `postprocess_args.abs_threshold` (optional), default to use the quantile defined by `binary quantile`
   - `postprocess_args.binary_quantile` (optional) (default=0.1)
3. reduce pixelation by performing binary closing followed by binary opening
4. format suite2p output to LIMS schema

#### Usage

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


![image](https://github.com/AllenInstitute/ophys_etl_pipelines/assets/10882060/54cdffd8-93b8-48b1-98ab-855a790eb1a6)
### Generate artifacts
![image](https://github.com/AllenInstitute/ophys_etl_pipelines/assets/10882060/c1b8d5f5-1b8d-424b-91b4-dd290e86c0be)
### Labeling App

### Training

### Inference