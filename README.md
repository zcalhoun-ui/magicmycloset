# Welcome to magicmycloset! 
This project combines algorithms, web design, and fashion. Using my actual clothing and outfits, I built a sparse tensor of top, bottom, and accessories/layering combinations to recommend new outfits. 

Once I had built this data set, I used it to self-teach myself a variety of recommendation systems, as well as SQL, via the python package SQL lite. 

`filtering.py` contains my final algorithm choice. 
It encodes seasonally filtered outfits into a 3D binary tensor (Top x Bottom x Accessories/Layers), applies Tucker decomposition with SVD initialization (rank=[12, 15, 20]) to reconstruct the tensor via low-rank approximation, and ranks the top six unseen combinations by their reconstructed score as a match confidence score.

`puretensor.py` contains the same algorithm as `filtering.py` but without the seasonal filter. 

`graph.py` uses Louvain community collection on the `puretensor.py` tensor to build a cluster graph. 

`first.py` is my first attempt at machine learning. I used stochastic gradient descent and L2 regularization on PARAFAC factorization. This was both less effective and more wasteful than the SVD algorithm, so I tabled it for now. 

There are also a number of versions of the data, stored in the folder: `training.`




