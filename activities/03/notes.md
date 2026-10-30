# Lecture 03 Activity: Notes

Name: Zjann Henry T. Cuajotor · Student ID: 2023-1949

## My photos (Parts 0 to 6)

5 photos, all taken by me with my phone on October 27, 2026:

- IMG_20261027_155352.jpg: mechanical keyboard with lights on my bed, used as MY_PICK for the edge kernels
- IMG_20261027_155700.jpg: kitchen cupboard, used for straight edges and large flat dark areas
- IMG_20261027_155748.jpg: coffee mug on our kitchen counter which was used as my everyday object for MobileNetV2
- IMG_20261027_155830.jpg: several bags on a bed, which is a cluttered scene to try to fool the network
- IMG_20261027_160252.jpg: my cat doing weird acrobatics, it was used for Grad-CAM

## My dataset (Part 7)

Categories: pen vs. pencil
Photos per category: 24 and 29
How I took them: Top down angle; held on hand, on numerous tables (my table, dinner table, glass table, etc.), on the floor, on beds and near other stuff. Lastly, for lighting it is either dim, dark and bright  
Final validation accuracy: transfer 1.00 · from scratch 0.62
Brand-new test photo: a black pencil with a pink eraser on cardboard box

## My kernel (Part 2c)

[[[0, 1, 2], [-1, 0, 1], [-2, -1, 0]]]
A diagonal edge detector. The positive weights are in the top-right corner and the negative weights in the bottom-left, so it responds where the top-right is brighter than the bottom-left. The weights sum to 0, so flat areas give about 0.

## AI and outside help

Used Gemini Pro for

- Code help and understanding
- Enhancing grammar
- Determining decisions on how to approach the picture taking for better data collection
