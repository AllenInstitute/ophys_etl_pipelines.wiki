## Change log in `src/ophys_etl/modules`

1. allow trace extraction to work with 0 ROIs  
a. [allow trace extraction to work with 0 rois · AllenInstitute/ophys_etl_pipelines@001a46e (github.com)](https://github.com/AllenInstitute/ophys_etl_pipelines/commit/001a46eb78b0029e2f82edb5bfce35e7d3ee2bab)
1. change np.int and np.float to 'int' and 'float' for compatibility with newer numpy versions where these are deprecated  
1. denoising fine-tuning  
a. improve logging for debugging issues  
b. add support for downsample
1. trace extraction  
 a. allow trace extraction to work with zero ROIs  

1. postprocess_rois  
a. include logic to ensure any empty ROI is removed  
1. event detection  
a. remove code dependent on the package FastLZero so it does not need to be imported. Reduplicate the code in the codebase. This is to fix import issues with that package.  
1. modified motion border check to not flag ROIs that are touching the border. The previous logic flagged ROIs that were touching the right or bottom borders but not the top or left borders.

## Exclusion label updates

