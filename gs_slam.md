第一个基于3d-gs的online-vslam方案

一个离线的场景优化的方法，如何应用在在线slam里面
1. 是否是3D-GS添加相机参数的优化，就是一个BA的过程
2. 那是否还需要提取视觉特征？
3. 是不是就是把地图点，修改成gs球，像素重投影误差修改成光度误差即可？
4. nerf里面又是怎么做的


nerf怎么做的？
- NeRF的优化不是都依赖有比较好的pose估计么

说是为nerf引入更好的深度先验，能够提高场景恢复的效果，似乎是的，在nerf中，如果每一张图片的每一个像素，都有深度，在采样时，就不需要采样那么多深度了

nerf-slam, 基于dense的单目vslam, 有了深度图以及uncertainty estimates (指的是深度的不确定性么?) NeRF就能很快收敛，甚至可以实时？于是尝试了一下
- Droid-SLAM
- probabilistic volumetric fusion
- Instant-NGP


