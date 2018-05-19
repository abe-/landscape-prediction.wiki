# An Earthology of Moving Landforms

![](https://github.com/abe-/landscape-prediction/blob/master/gifs/meanders-orig-pred-opt.gif)

Notes pad: https://etherpad.servus.at/p/moving-landforms

This presentation: https://github.com/abe-/landscape-prediction/wiki/An-Earthology-of-Moving-Landforms

A recent presentation by Jussi Parikka about the project: https://youtu.be/aAMo3bxZVkw?t=8h7m16s

Notes on the previous transmediale workshop: https://github.com/abe-/landscape-prediction




![](https://github.com/abe-/landscape-prediction/blob/master/gifs/bk.gif)




# Landscape Prediction

**Time dimension in satellite imagery**

- how the temporal dimension affects to the operative nature of aerial imagery 

- Ref: [Conditions of Visuality Under the Anthropocene and Images of the Anthropocene to Come](https://www.e-flux.com/journal/63/60882/conditions-of-visuality-under-the-anthropocene-and-images-of-the-anthropocene-to-come/) Irmgard Emmelhainz

**Machine Learning in computer vision**

- how machines see / produce vision in the context of ML

- Ref: [Ways of Machine Seeing: An introduction](http://www.aprja.net/ways-of-machine-seeing-an-introduction/), Geoff Cox




![](https://github.com/abe-/landscape-prediction/blob/master/gifs/bk.gif)



# Video Prediction - Next Frame Prediction

- Given a set of frames (10 frames) -> what is the next frame?

- Two main approaches:

  - ConvLSTM, Convolutional Long Short Term Memory Network

  - GAN, Generative Adversarial Networks 




![](https://github.com/abe-/landscape-prediction/blob/master/gifs/bk.gif)




# PredNet

"Deep Predictive Coding Networks for Video Prediction and Unsupervised Learning" 

Bill Lotter, Gabriel Kreiman, and David Cox (2016) -> [Github](https://coxlab.github.io/prednet/)

![](https://coxlab.github.io/prednet/plots/caltech_montage_extrap_1.gif)





![](https://github.com/abe-/landscape-prediction/blob/master/gifs/bk.gif)




# LandPreds: A wrapper on top of these video-prediction networks

- It eases the creation of predictions

- Tools for augmenting and randominsing data

- Scrapers to download data from GEE Timelapse

- Viewers and Generators

<img src="https://github.com/abe-/landscape-prediction/raw/master/gifs/diffusion-64.gif" width="600px">




![](https://github.com/abe-/landscape-prediction/blob/master/gifs/bk.gif)




# [LandPreds] Installation

### 1. Get the platform

This is a project that relies on python2.7, pip, virtualenv and git:

#### python 2.7 + pip + virtualenv

Linuxes and MacOSX have python 2.7 as preinstalled language. You only need to get pip and virtual env. In case of Debian/Ubuntu, this is achived with:
```
sudo apt-get install python-pip
sudo pip install virtualenv
```
In case of MacOSX:
```
sudo easy_install pip
sudo pip install virtualenv
```

In case of Windows, a good guide to install this platform [can be reached here](http://timmyreilly.azurewebsites.net/python-pip-virtualenv-installation-on-windows/).


#### git as code and documentation repository

[here's a quick installation guide for Linux/Mac/Win](https://www.atlassian.com/git/tutorials/install-git#linux)


### 2. Clone the project and create its virtual environment

To retrieve the updated version of this project you need to clone this repository:
```
git clone https://github.com/abe-/landscape-prediction.git
```
Enter then in its folder and create a python environment for it:
```
cd landscape-prediction
virtualenv -p /usr/bin/python2.7 env
source env/bin/activate
```





![](https://github.com/abe-/landscape-prediction/blob/master/gifs/bk.gif)





# How to use this tool

### 1. Initialize a project

The basic entity of this Landscape Prediction platform is the landpred project. A landpred project is a structure of files and folders aimed to ease the creation of landscape predictions. It encapsulates both the datasets and the neural network within a single directory so that it can be easily transfered to remote training computers and obtain back their results.

To create a landpred the only you need to give a name. Then, inslde the project's main folder, you run:
```
python create_landpred.py LANDPREDNAME
```
Each landpred is a directory initially stored inside the folder "LandPreds". It contains all the necessary files to be trained on a properly configured machine. They are placed dierctly inside this main directory. Additionally, each landpred contains three folders:
```
Data/
Models/
Exports/
```
where the datasets, the obtained models and the prediction results will be stored, respectively.





![](https://github.com/abe-/landscape-prediction/blob/master/gifs/bk.gif)




# Steps in ML video prediction:


1. [COLLECTING] First, we need to obtain and prepare datasets

2. [PREPROCESS] Then, the data is processed into a suitable format for the NN to wok

3. [TRAINING] Now the model can be trained. This produces models able to produce frame t+1

4. [FINETUNING] A second training to produce longer predictions (between 5 and 10 frames ahead)

5. [EVALUATION] Tests to visually check the predictions

6. [PREDICT] Now we have a model that is able to produce predictions from incoming sequences of images


[f1, f2, f3,..., f10.png] **-> [ MODEL ] ->** [ f11, f12, f13, ....]



![](https://github.com/abe-/landscape-prediction/blob/master/gifs/bk.gif)





# Let's populate the project with sample data:

The folder **sample-data** contains a dataset of images of a procedurally animated animation. The source code of the generator (Processing) is available in the **generators** folder.

To train a model with this data, we need to copy these 3 directories (Train, Test, Val) to the Data directory of your landpred. For instance:
```
cd LandPreds/sample
cp -r ../../sample-data/* Data/
```



![](https://github.com/abe-/landscape-prediction/blob/master/gifs/bk.gif)




# The settings.py file

Now we might adjust some settings of the training process. This can be done by editing the settings.py file. 

This file stores the WIDTH and HEIGHT parameters of the predicted images. In order not to overload the memory of the computer, we are forced to used small sizes (128x128, 64x64, 170x128...)

Other hyperparameters of the model can be configured here:

```
NT=10                  # Number of frames to take into account before prediction
EXTRAP=5               # Predicted frames in the finetuning process
NB_EPOCH=100           # Number of times the NN goes through a set of samples
SAMPLES_PER_EPOCH=125  # Samples per epoch
N_SEQ_VAL=32           # Number of validating sequences
BATCH_SIZE=4           # Number of samples the NN analyses in parallel
LR=0.002               # Learning rate
```

Let's setup with NB_EPOCH=10, SAMPLES_PER_EPOCH=10 and N_SEQ_VAL=2




![](https://github.com/abe-/landscape-prediction/blob/master/gifs/bk.gif)




# Pre-process the data

Now we need to prepare the data to be analyzed by the neural network. To do this, we need to install some python dependencies:
```
pip install numpy
pip install scipy
pip install pillow
```
And then run the command:

```
python process_data.py
```

It will transform the images into matrices of numbers that will be conveniently store insided the Data folder as well.




![](https://github.com/abe-/landscape-prediction/blob/master/gifs/bk.gif)




# Training. The ML dependencies - installing Tensorflow and Keras

The PredNet video-predicting network is built on top of the Machine Learning platforms Keras (v2.0.6) and Tensorflow (v1.2.1).

Tensorflow installation steps can be found [here](https://www.tensorflow.org/versions/r1.2/install/install_linux#the_url_of_the_tensorflow_python_package). Summarized:

**If LINUX with CPU only:**
```
pip install --upgrade https://storage.googleapis.com/tensorflow/linux/cpu/tensorflow-1.2.1-cp27-none-linux_x86_64.whl
```
If LINUX with GPU:
```
pip install --upgrade https://storage.googleapis.com/tensorflow/linux/gpu/tensorflow_gpu-1.2.1-cp27-none-linux_x86_64.whl
```
**If MAC with CPU only:**
```
pip install --upgrade https://storage.googleapis.com/tensorflow/mac/cpu/tensorflow-1.2.1-py2-none-any.whl
```
if MAC with GPU: (tensor flow v. 1.1 !!)
```
pip install --upgrade https://storage.googleapis.com/tensorflow/mac/gpu/tensorflow_gpu-1.1.0-py2-none-any.whl
```
Now we proceed with the installation of Keras (and other dependencies that will be installed as well):
```
pip install keras==2.0.6
pip install hickle
pip install matplotlib
```




![](https://github.com/abe-/landscape-prediction/blob/master/gifs/bk.gif)





### Training the model 

Now we are able to train a model with the sample data:
```
python train.py
```
The process will display some useful information about how the learning evolves. When finished, it will have created a model inside the Models folder, and made a copy of it inside a separate folder.

This model will have being trained to produce the t+1 frame of a sequence of frames. As we are interested in longer predictions, we need to train a bit more the model (to finetune it) so that is can extrapolate several future frames:
```
python  extrap_finetune.py
```
This will create two additional Model files, the ones corresponding to the finetuned model.






![](https://github.com/abe-/landscape-prediction/blob/master/gifs/bk.gif)




### Evaluating the model

Finally, we need to test the model. To evaluate what the neural network has learnt we need to run:
```
python evaluate.py -ft EXTRAP_FRAME
```
where EXTRAP_FRAME is the frame number from where extrapolation will start to be produced. 

This will produce a set of tests and plots displaying the prediction against the actual frames (the so-called "ground truth").

<img src="https://github.com/abe-/landscape-prediction/raw/master/gifs/plot_4.png">

The tests can be reviewed with a simple processing tool, "tests_viewer", that will animate the results:

<img src="https://github.com/abe-/landscape-prediction/raw/master/gifs/gen0.gif" width="768">

To export either the visualisations produced by this tool or the tiles themselves as a gif animation we have the convert tool provided by imagemagick:
```
convert g???.png  -set delay 25  cn-orig-pred.gif
```




![](https://github.com/abe-/landscape-prediction/blob/master/gifs/bk.gif)




### Producing a longer extrapolation of the prediction

A final script will allow us to produce with the extrap_finetuned model a longer extrapolation:
```
# python predict.py dir_of_test_imgs -pf number_of_frames_to_predict 

python evaluate_future.py Data/Test/0270 -pf 32
```
<img src="https://github.com/abe-/landscape-prediction/raw/master/gifs/waves.gif" width="600px">





![](https://github.com/abe-/landscape-prediction/blob/master/gifs/bk.gif)






# Video Prediction and Earth Surfaces

<img src="https://mothership.sg/wp-content/uploads/2016/11/google-earth-timelapse-singapore.jpg" width="500px">

- The archives of (USGS/NASA) Landsat 1-8 and (EU/ESA) Sentinel 2A contain 33 years of satellite imagery

- This data is offered as a service by Google Earth Engine -deeply connected to their cloud platforms

- It is offered also as an interactive tool, the [Google Earth Timelapse](https://earthengine.google.com/timelapse)

- Here, each frame represents a year. To predict frames means to predict future landscapes.





![](https://github.com/abe-/landscape-prediction/blob/master/gifs/bk.gif)




# Some examples:


## Irrigation crops in Kansas

Dataset: a large area of irrigated fields was downloaded and analyzed. 

<img src="https://github.com/abe-/landscape-prediction/raw/master/gifs/irrigation-crops.gif" width=768px>

This presentation: https://github.com/abe-/landscape-prediction/wiki/An-Earthology-of-Moving-Landforms



![](https://github.com/abe-/landscape-prediction/blob/master/gifs/bk.gif)




## Fast meandering rivers


Dataset: rivers in Peru and Brasil, tracked manually over Google's Timelapse

<img src="https://github.com/abe-/landscape-prediction/raw/master/gifs/meanders-orig-pred-opt.gif" width=768px>

<img src="https://github.com/abe-/landscape-prediction/raw/master/gifs/meanders-pred-pred-opt.gif" width=768px>

This presentation: https://github.com/abe-/landscape-prediction/wiki/An-Earthology-of-Moving-Landforms

This presentation: https://github.com/abe-/landscape-prediction/wiki/An-Earthology-of-Moving-Landforms



![](https://github.com/abe-/landscape-prediction/blob/master/gifs/bk.gif)





## Water reservoirs in Spain

Dataset: retrieved from a national public database 

<img src="https://github.com/abe-/landscape-prediction/raw/master/gifs/dams-e100.gif" width=768px>



![](https://github.com/abe-/landscape-prediction/blob/master/gifs/bk.gif)




# Available datasets to analyze today:

### Browncoal mining

Dataset: Wikipedia (manually); [OpenSourceCoal.org](opensourcecoal.org/df_coal_production.php)

<img src="https://github.com/abe-/landscape-prediction/raw/master/gifs/browncoal.png" width="400px">



### Meandering activity of the rivers of the Ganges basin

Dataset: Manually tracked from Google TimeLapse

<img src="https://github.com/abe-/landscape-prediction/raw/master/gifs/ganges.png" width="400px">



### Crawling dunes in the Sahara desert

Dataset: A bbox area downloaded procedurally. BBoxes (obtained via the tool [BBoxFinder](http://bboxfinder.com)) can be introduced in the settings file and transformed into a downloadable point-list file via the script _tiled-coords.py_.

<img src="https://github.com/abe-/landscape-prediction/raw/master/gifs/dunes.png" width="400px">




### Retreating glaciers

Dataset: [World Glacier Inventory](https://nsidc.org/data/glacier_inventory/query.html)

<img src="https://github.com/abe-/landscape-prediction/raw/master/gifs/glacier.png" width="400px">




### Agricultural activity around the Nile

Dataset: Manually tracked from Google TimeLapse

<img src="https://github.com/abe-/landscape-prediction/raw/master/gifs/nile.png" width="400px">




### Chinese cities

Dataset: online database. Low zoom.

<img src="https://github.com/abe-/landscape-prediction/raw/master/gifs/cn-cities.png" width="400px">



### US cities
   
Dataset: online database. Higher zoom.

<img src="https://github.com/abe-/landscape-prediction/raw/master/gifs/usa-cities.png" width="400px">




### Deforestation in the Amazons 

Dataset: A set of bbox areas downloaded procedurally

<img src="https://github.com/abe-/landscape-prediction/raw/master/gifs/deforestation.png" width="400px">


### Timelapse video: cloud timelapses

Dataset: Videos downloaded from archive.org

<img src="https://github.com/abe-/landscape-prediction/raw/master/gifs/clouds.png" width="400px">


Also:
- Crops in Kansas
    
- dams in Spain
    
- Ice cover around the North Pole (Russia, Greenland, 



![](https://github.com/abe-/landscape-prediction/blob/master/gifs/bk.gif)





# Point clouds

### Terrapattern

[http://terrapattern.com](http://terrapattern.com)

"Similar-image search" for satellite photos. It's an open-source tool for discovering "patterns of interest" in unlabeled satellite imagery—a prototype for exploring the unmapped, and the unmappable (Golan Levin, David Newbury, Kyle McDonald et al.)

![](http://www.terrapattern.com/images/demo_school_bus_depots.jpg)




![](https://github.com/abe-/landscape-prediction/blob/master/gifs/bk.gif)




### Descartes Lab

"A data refinery". Its geovisual search is a remake of Terrapattern: [https://www.descarteslabs.com/search.html](https://www.descarteslabs.com/search.html). No geojson exports of search results, though...




![](https://github.com/abe-/landscape-prediction/blob/master/gifs/bk.gif)




### Sky Truth

"If you can see it, you can change it". Sharing the view from space to motivate people to protect the environment.

- Crowdsourced databases, such as [FrackFinder](http://frack.skytruth.org/frackfinder)

- [https://www.skytruth.org/](https://www.skytruth.org/)




![](https://github.com/abe-/landscape-prediction/blob/master/gifs/bk.gif)





# Extracting data

### Orbital Insight

<img src="https://cdn.satellitetoday.com/wp-content/uploads/2017/05/solutiuons_oil_carousel_01.jpg" width="650px">




![](https://github.com/abe-/landscape-prediction/blob/master/gifs/bk.gif)





# Time-based satellite and data-based moving images


### EU Sentinel EOBrowser

[https://apps.sentinel-hub.com/eo-browser/](https://apps.sentinel-hub.com/eo-browser/)




![](https://github.com/abe-/landscape-prediction/blob/master/gifs/bk.gif)




### EarthTime.org

By CMU Create at Carneggie Mellon, the developers of TimeMachine, the platform behind Google Earth Timelapse.

[https://earthtime.org](https://earthtime.org)




![](https://github.com/abe-/landscape-prediction/blob/master/gifs/bk.gif)




### Global Forest Watch

"Forest monitoring designed for action"

[https://www.globalforestwatch.org/map/3/15.00/27.00/ALL/grayscale/loss,forestgain,forest2000?tab=analysis-tab&begin=2001-01-01&end=2017-01-01&threshold=30&dont_analyze=true](https://www.globalforestwatch.org/map/3/15.00/27.00/ALL/grayscale/loss,forestgain,forest2000?tab=analysis-tab&begin=2001-01-01&end=2017-01-01&threshold=30&dont_analyze=true)



![](https://github.com/abe-/landscape-prediction/blob/master/gifs/bk.gif)




### EarthNow.com

"Our Earth in real time, all the time". Streaming services meant for (examples they cite):

- Catch illegal fishing ships in the act

- Watch hurricanes and typhoons as they evolve

- Detect forest fires the moment they start

- ...

"Via a constellation of advanced imaging satellites, EarthNow will deliver an unprecedented and highly valuable user experience: continuous **real-time video of the Earth enhanced by machine intelligence**." 

[http://earthnow.com](http://earthnow.com)





![](https://github.com/abe-/landscape-prediction/blob/master/gifs/bk.gif)



### HyperScout - cosine.nl

"HyperScout is the first ever miniaturized hyperspectral imager with its own brain." A product of a company specialised in nano and microsatellites, [cosine.nl](cosine.nl)

[http://hyperscout.nl](http://hyperscout.nl/)






![](https://github.com/abe-/landscape-prediction/blob/master/gifs/bk.gif)



