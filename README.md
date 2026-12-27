# Welcome to magicmycloset! 
This project combines algorithms, math, and fashion. Using my actual clothing and outfits, I built a sparse tensor of top, bottom, and accessories/layering combinations to recommend new outfits. 

Once I had built this data set, I used it to self-teach myself a variety of recommendation systems, as well as SQL, via the python package SQlite. 

`puretensor.py` contains my final algorithm choice. 
It combines the coded clothing pieces into a 3D binary tensor (Top x Bottom x Accessories/Layers), applies Tucker decomposition with SVD initialization (rank=[12, 15, 20]) to reconstruct the tensor via low-rank approximation, and ranks the top 10 unseen combinations by their highest reconstructed score, excluding starting outfits.

`filtering.py` contains the same algorithm as `puretensor.py` but only runs the model on clothing identified as appropriate for a given season. It also returns the combinations as a .json file for the demo version of this algorithm in my portfolio.  

`graph.py` uses Louvain community collection on the `puretensor.py` tensor to build a cluster graph. 

`first.py` is my first attempt at machine learning. Using only the numpy package, I used stochastic gradient descent and L2 regularization on PARAFAC factorization. This was both less effective and more wasteful than the SVD algorithm, so I tabled it for now. 

The different data assorted with this project are attached in the folder `data`:

 - `identifier.csv` contains Unique and Matrix ID of each item, a word description of the item, and its seasonal appropriateness (marked as a 1 or 0 for columns for each season)
 - `matrix.csv` contains the starting outfits, using the IDs I made for them
 - `matrix.numerical.csv` contains the same matrix, but with a redo of the IDs to exclude letters so that they could be float forms for the linear algebra algorithm







