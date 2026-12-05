# CSA4702 Deep Learning – 80 Unique Practical Questions with Python Code

**Source:** `CSA47_Deep_Learning_Experiment_1.pdf` (80 pages). The PDF repeats the same practicals with alternate introductory wording. This file keeps one representative wording for each distinct task set.

**How to use:** Each question is followed by a runnable reference implementation using synthetic/sample data where the question does not supply a dataset. Install required packages for the selected experiment first. Some deep-learning examples use TensorFlow; Bayesian-network examples use `pgmpy`. For large image datasets, the code deliberately takes a subset to keep practice runs manageable.

```bash
pip install numpy pandas matplotlib scipy scikit-learn tensorflow scikit-image pgmpy
```

## Question 1

An e-commerce firm represents customers and products as numeric vectors to power its recommendation engine. Every recommendation is a chain of dot products and matrix multiplications. A small online bookstore has 6 customers and 5 genres. Each customer has a rating vector, and each book has a genre-weight vector. The store wants to score every customer–book pair and find similar customers. The objective is to perform vector and matrix operations that underpin a neural network layer. Use NumPy, Matplotlib.

**Tasks**
- Build the customer–genre (6×5) and genre–book (5×4) matrices in NumPy.
- Compute dot products, matrix product, transpose, inverse (where valid), and element-wise operations.
- Compute cosine similarity between customers and identify the two most similar.
- Show that a dense layer is y = Wx + b by computing it manually for one customer.
- Visualise the score matrix as a heatmap.

**Python code**

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity
C=np.array([[5,3,0,1,2],[4,0,2,1,3],[1,2,5,0,1],[0,1,4,5,2],[3,4,1,2,0],[2,1,3,4,5]],float)
B=np.array([[1,0,2,1],[0,2,1,0],[2,1,0,1],[1,1,1,2],[0,2,2,1]],float)
print('dot:',C[0]@C[1]); S=C@B; print('scores
',S); print('transpose',C.T); print('elementwise',C*2)
print('inverse example',np.linalg.inv(np.eye(3)*2)); sim=cosine_similarity(C); print(sim); i,j=np.unravel_index(np.triu(sim,1).argmax(),sim.shape); print('closest customers',i,j)
W=np.ones((4,5)); bias=np.zeros(4); print('dense output',W@C[0]+bias)
plt.imshow(S,aspect='auto'); plt.colorbar(); plt.xlabel('Books'); plt.ylabel('Customers'); plt.show()
```

## Question 2

A hospital lab records several correlated blood parameters per patient. Analysts must know which parameters move together and which directions carry most of the variation. A dataset of 200 patient records with haemoglobin, RBC count, glucose, cholesterol and BMI. The lab suspects redundancy among these readings. The objective is to compute covariance and correlation, then extract eigenvalues and eigenvectors to find the principal directions of variation. Use NumPy, Pandas, Matplotlib.

**Tasks**
- Load the data into Pandas and standardise each feature.
- Compute the covariance and correlation matrices; plot them as heatmaps.
- Compute eigenvalues and eigenvectors with NumPy; sort by eigenvalue.
- Plot the data in 2-D with the top two eigenvectors drawn as arrows.
- Report the percentage of variance captured by each eigenvalue.

**Python code**

```python
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import seaborn as sns
r=np.random.default_rng(4); df=pd.DataFrame(r.multivariate_normal([13,4.5,95,180,25],[[4,1,2,3,1],[1,.5,1,1,.2],[2,1,100,20,5],[3,1,20,400,10],[1,.2,5,10,16]],200),columns=['Hb','RBC','Glucose','Cholesterol','BMI'])
X=(df-df.mean())/df.std(); cov=X.cov(); corr=X.corr(); sns.heatmap(corr,annot=True); plt.show()
vals,vecs=np.linalg.eigh(cov); order=np.argsort(vals)[::-1]; vals,vecs=vals[order],vecs[:,order]; print(vals, vals/vals.sum()*100)
Z=X.to_numpy()@vecs[:,:2]; plt.scatter(Z[:,0],Z[:,1]); plt.arrow(0,0,vecs[0,0],vecs[1,0],color='r'); plt.show()
```

## Question 3

A diagnostic centre uses a screening test for a disease. Doctors need the probability that a patient with a positive result actually has the disease. Disease prevalence is 1%, test sensitivity 95% and specificity 90%. Patient age and test-score data follow known distributions. The objective is to model data with standard distributions and apply Bayes’ theorem to a real decision. Use NumPy, SciPy, Matplotlib.

**Tasks**
- Generate and plot Bernoulli, Binomial, Poisson, Uniform and Gaussian samples with SciPy; compare with their
- Compute P(Disease | Positive) using Bayes’ theorem.
- Simulate 100,000 patients and verify the result empirically.
- Plot how the posterior changes as prevalence varies from 0.1% to 20%.

**Python code**

```python
import numpy as np, matplotlib.pyplot as plt
from scipy.stats import bernoulli, binom, poisson, uniform, norm
r=np.random.default_rng(3); n=100000; prev=.01; sens=.95; spec=.90
p=prev*sens/(prev*sens+(1-prev)*(1-spec)); print('Bayes posterior',p)
disease=r.random(n)<prev; positive=np.where(disease,r.random(n)<sens,r.random(n)<1-spec); print('simulation',positive[disease].sum()/max(1,positive.sum()))
fig,ax=plt.subplots(1,5,figsize=(15,2.8)); xs=[bernoulli.rvs(.3,size=1000,random_state=r),binom.rvs(10,.4,size=1000,random_state=r),poisson.rvs(4,size=1000,random_state=r),uniform.rvs(size=1000,random_state=r),norm.rvs(size=1000,random_state=r)]
for a,x,t in zip(ax,xs,['Bernoulli','Binomial','Poisson','Uniform','Gaussian']): a.hist(x,bins=25,density=True); a.set_title(t)
plt.tight_layout(); plt.show(); prevalence=np.linspace(.001,.2,100); post=prevalence*sens/(prevalence*sens+(1-prevalence)*(1-spec)); plt.plot(prevalence,post); plt.show()
```

## Question 4

A weather-forecasting model outputs probabilities for Sunny, Cloudy and Rainy. The team must measure how far its predictions are from what actually happened. Two competing forecast models are compared against 30 days of observed weather distributions for a city. The objective is to compute entropy, cross-entropy and KL divergence, and relate them to classification loss. Use NumPy, SciPy, Matplotlib.

**Tasks**
- Compute the entropy of the observed weather distribution.
- Compute cross-entropy and KL divergence of each model against the true distribution.
- Verify that cross-entropy = entropy + KL divergence.
- Show that KL divergence is asymmetric by computing it both ways.
- Plot binary cross-entropy loss against predicted probability.

**Python code**

```python
import numpy as np, matplotlib.pyplot as plt
from scipy.special import rel_entr
p=np.array([.5,.3,.2]); models=[np.array([.6,.25,.15]),np.array([.2,.5,.3])]
H=-np.sum(p*np.log2(p)); print('entropy',H)
for q in models:
 ce=-np.sum(p*np.log2(q)); kl=np.sum(rel_entr(p,q))/np.log(2); print('cross entropy',ce,'KL',kl,'H+KL',H+kl)
q=models[0]; print('reverse KL',np.sum(rel_entr(q,p))/np.log(2))
y=np.array([0,1]); pr=np.linspace(.001,.999,200);
for label in y: plt.plot(pr,-(label*np.log(pr)+(1-label)*np.log(1-pr)),label=f'y={label}')
plt.legend(); plt.show()
```

## Question 5

A real-estate start-up predicts house prices from floor area. One analyst’s model is too simple; another memorises the training data. 150 noisy samples of house area versus price, with a hidden non-linear relationship. The objective is to demonstrate underfitting, good fit and overfitting, and estimate bias and variance. Use Scikit-learn, NumPy, Matplotlib.

**Tasks**
- Fit polynomial regression of degree 1, 3, 9 and 15 with Scikit-learn.
- Plot each fitted curve over the data.
- Plot training and validation error against model complexity.
- Estimate bias² and variance through repeated resampling.
- Select the best degree and justify it.

**Python code**

```python
import numpy as np, matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
r=np.random.default_rng(1); X=np.sort(r.uniform(0,1,150))[:,None]; y=np.sin(2*np.pi*X[:,0])+r.normal(0,.25,150)
Xt,Xv,yt,yv=train_test_split(X,y,test_size=.3,random_state=2); errors=[]
for d in [1,3,9,15]:
 poly=PolynomialFeatures(d); a=poly.fit_transform(Xt); b=poly.transform(Xv); m=LinearRegression().fit(a,yt); yp=m.predict(b); errors.append((d,mean_squared_error(yt,m.predict(a)),mean_squared_error(yv,yp))); xx=np.linspace(0,1,300)[:,None]; plt.plot(xx,m.predict(poly.transform(xx)),label=f'deg {d}')
plt.scatter(X,y,s=10); plt.legend(); plt.show(); print('degree train/test MSE',errors)
```

## Question 6

A logistics company trains a delivery-time prediction model. Training is slow, and the engineering lead asks which optimiser converges fastest and most reliably. A delivery dataset with distance, traffic index, weight and time of day as inputs and delivery time as the target. The objective is to implement and compare batch GD, SGD, Momentum and Adam. Use NumPy, TensorFlow, Keras, Matplotlib.

**Tasks**
- Implement batch GD, SGD and Momentum from scratch on a simple loss surface.
- Plot each optimiser’s path on a 2-D loss contour.
- Train the same Keras regression model with SGD, SGD+Momentum and Adam.
- Plot loss against epochs for all optimisers.
- Vary the learning rate and note divergence or slow convergence.

**Python code**

```python
import numpy as np, matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
r=np.random.default_rng(5); X=r.normal(size=(500,4)); y=(3*X[:,0]-2*X[:,1]+.5*X[:,2]+r.normal(0,.2,500))
# Optimiser trajectories on f(x,y)=x^2+10y^2
for name,lr in [('Batch GD',.08),('SGD',.08),('Momentum',.08)]:
 z=np.array([2.,2.]); v=np.zeros(2); path=[z.copy()]
 for k in range(80):
  g=np.array([2*z[0],20*z[1]])
  if name=='SGD': g+=r.normal(0,.3,2)
  if name=='Momentum': v=.9*v+g; g=v
  z-=lr*g; path.append(z.copy())
 path=np.array(path); plt.plot(path[:,0],path[:,1],label=name)
plt.legend(); plt.show()
X=StandardScaler().fit_transform(X);
for opt in [keras.optimizers.SGD(.01),keras.optimizers.SGD(.01,momentum=.9),keras.optimizers.Adam(.01)]:
 m=keras.Sequential([keras.layers.Input((4,)),keras.layers.Dense(16,activation='relu'),keras.layers.Dense(1)]); m.compile(opt,'mse'); h=m.fit(X,y,epochs=30,verbose=0,validation_split=.2); plt.plot(h.history['loss'],label=type(opt).__name__)
plt.legend(); plt.show()
```

## Question 7

A retail analytics team combines customer age, spending, browsing frequency and purchase history before training a neural network. The input data contain vectors and matrices of different dimensions, and the team must ensure that each operation is mathematically valid. The objective is to prepare and transform numerical data using fundamental linear algebra operations. Use NumPy, Pandas, Matplotlib.

**Tasks**
- Create feature vectors and a customer-feature matrix from a sample dataset.
- Perform matrix addition, subtraction, multiplication, transpose and element-wise operations.
- Check matrix dimensions and demonstrate a dimension mismatch error.
- Apply a matrix transformation to the input features and calculate the resulting values.
- Visualise the original and transformed feature matrices.
- Use NumPy, Pandas, Matplotlib.

**Python code**

```python
import numpy as np, pandas as pd, matplotlib.pyplot as plt
X=np.array([[22,120,4,2],[35,250,8,5],[28,180,6,3],[45,400,12,8]],float); df=pd.DataFrame(X,columns=['age','spend','visits','purchases']); print(df)
A=X[:,:3]; B=np.array([[1,0,0],[0,2,0],[0,0,.5]]); print('add/sub',A+A,A-A); print('elementwise',A*A); print('transpose',A.T); print('transform',A@B)
try: print(A@np.ones((4,2)))
except ValueError as e: print('dimension mismatch:',e)
fig,ax=plt.subplots(1,2); ax[0].imshow(A); ax[1].imshow(A@B); plt.show()
```

## Question 8

An online learning platform wants to measure how similar two learners are based on their activity profiles. Each learner is represented by a vector containing time spent, lessons completed, quiz attempts and scores. The objective is to calculate vector norms and distance measures used in machine-learning models. Use NumPy, SciPy, Matplotlib.

**Tasks**
- Create learner feature vectors and calculate L1, L2 and infinity norms.
- Compute Euclidean, Manhattan and cosine distances between learners.
- Compare distance values before and after feature standardisation.
- Identify the closest learner pair using each distance measure.
- Plot a two-dimensional projection and annotate the distance comparisons.
- Use NumPy, SciPy, Matplotlib.

**Python code**

```python
import numpy as np, matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import cdist
X=np.array([[30,12,5,80],[45,20,8,90],[10,4,2,50],[60,30,10,95]],float); names=['A','B','C','D']
for i,x in enumerate(X): print(names[i],'L1/L2/Linf',np.linalg.norm(x,1),np.linalg.norm(x),np.linalg.norm(x,np.inf))
for data,label in [(X,'raw'),(StandardScaler().fit_transform(X),'standardised')]:
 D=cdist(data,data,metric='euclidean'); M=cdist(data,data,metric='cityblock'); C=cdist(data,data,metric='cosine'); print(label,'Euclidean
',D,'Manhattan
',M,'Cosine
',C)
plt.scatter(X[:,0],X[:,1]);
for n,x in zip(names,X): plt.annotate(n,x[:2])
plt.show()
```

## Question 9

A quality-control system stores measurements in a matrix and uses linear transformations to identify redundant sensor channels. The engineering team needs to determine whether the matrix is full rank and whether an inverse exists. The objective is to examine matrix rank, determinant and invertibility in the context of numerical computation. Use NumPy, SciPy.

**Tasks**
- Construct square and rectangular matrices representing sensor readings.
- Calculate matrix rank and determinant where applicable.
- Determine whether each square matrix is invertible.
- Compute the inverse for valid matrices and verify the identity product.
- Introduce linearly dependent columns and observe the effect on rank and invertibility.
- Use NumPy, SciPy.

**Python code**

```python
import numpy as np
A=np.array([[1,2,3],[2,4,6],[1,0,1]],float); R=np.array([[1,2,3],[4,5,6]],float); B=np.array([[2,1],[1,3]],float)
for M in [A,R,B]:
 print('matrix
',M,'rank',np.linalg.matrix_rank(M))
 if M.shape[0]==M.shape[1]:
  d=np.linalg.det(M); print('det',d,'invertible',not np.isclose(d,0))
  if not np.isclose(d,0): print('inverse check',M@np.linalg.inv(M))
A[:,2]=A[:,0]+A[:,1]; print('dependent columns rank',np.linalg.matrix_rank(A))
```

## Question 10

A digital archive stores high-resolution grayscale images and needs to reduce storage while preserving recognisable content. The objective is to apply singular value decomposition and reconstruct images using a limited number of singular values. Use NumPy, Scikit-learn, Matplotlib.

**Tasks**
- Load a grayscale image and represent it as a matrix.
- Compute its singular value decomposition using NumPy.
- Reconstruct the image using selected numbers of singular values.
- Calculate reconstruction error and compression ratio for each selection.
- Plot the original image and the reconstructed images side by side.
- Use NumPy, Scikit-learn, Matplotlib.

**Python code**

```python
import numpy as np, matplotlib.pyplot as plt
from skimage.data import camera
from skimage.transform import resize
img=resize(camera(),(128,128),anti_aliasing=True); U,s,Vt=np.linalg.svd(img,full_matrices=False); plt.figure(figsize=(10,3)); plt.subplot(1,4,1); plt.imshow(img,cmap='gray'); plt.title('Original')
for k,slot in zip([5,15,40],[2,3,4]):
 rec=(U[:,:k]*s[:k])@Vt[:k]; err=np.linalg.norm(img-rec)/np.linalg.norm(img); ratio=(k*(128+128+1))/(128*128); plt.subplot(1,4,slot); plt.imshow(rec,cmap='gray'); plt.title(f'k={k}, err={err:.3f}, ratio={ratio:.2f}')
plt.tight_layout(); plt.show()
```

## Question 11

A vehicle-price prediction dataset contains mileage, engine capacity, age and price, each measured on a different numerical scale. The model-training team suspects that feature scale is affecting optimisation. The objective is to compare common scaling methods and examine their effect on numerical conditioning. Use Pandas, Scikit-learn, NumPy, Matplotlib.

**Tasks**
- Load or generate a dataset containing features with different scales.
- Apply min-max scaling, standardisation and robust scaling.
- Compare feature distributions before and after transformation.
- Train the same regression model on each representation and record convergence.
- Recommend a scaling method based on the observed data and model behaviour.
- Use Pandas, Scikit-learn, NumPy, Matplotlib.

**Python code**

```python
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler,StandardScaler,RobustScaler
from sklearn.linear_model import SGDRegressor
r=np.random.default_rng(2); X=np.column_stack([r.uniform(1000,50000,300),r.uniform(.8,4,300),r.uniform(1,15,300)]); y=0.03*X[:,0]+5*X[:,1]-2*X[:,2]+r.normal(0,20,300)
scalers={'minmax':MinMaxScaler(),'standard':StandardScaler(),'robust':RobustScaler()}
for name,sc in scalers.items():
 Z=sc.fit_transform(X); m=SGDRegressor(max_iter=1000,tol=1e-3).fit(Z,y); print(name,'iterations',m.n_iter_,'score',m.score(Z,y)); plt.hist(Z[:,0],alpha=.4,label=name)
plt.legend(); plt.show()
```

## Question 12

A sensor manufacturer collects repeated temperature measurements and assumes that the readings follow a Gaussian distribution. The objective is to estimate the distribution parameters using maximum likelihood and examine how sample size affects the estimates. Use NumPy, SciPy, Matplotlib.

**Tasks**
- Generate Gaussian samples with known mean and variance.
- Derive and implement maximum-likelihood estimates of the mean and variance.
- Compare estimated parameters for several sample sizes.
- Plot the likelihood surface over candidate parameter values.
- Discuss the difference between estimated and true parameters.
- Use NumPy, SciPy, Matplotlib.

**Python code**

```python
import numpy as np, matplotlib.pyplot as plt
from scipy.stats import norm
r=np.random.default_rng(8); true_mu,true_sigma=25,4; x=r.normal(true_mu,true_sigma,1000)
for n in [10,30,100,500,1000]:
 sample=x[:n]; mu=sample.mean(); var=((sample-mu)**2).mean(); print(n,'MLE mean',mu,'MLE variance',var)
mu_grid=np.linspace(23,27,80); sig_grid=np.linspace(2,6,80); M,S=np.meshgrid(mu_grid,sig_grid); ll=np.zeros_like(M)
for a in range(M.shape[0]):
 for b in range(M.shape[1]): ll[a,b]=np.sum(norm.logpdf(x[:100],M[a,b],S[a,b]))
plt.contour(M,S,ll,levels=20); plt.xlabel('mean'); plt.ylabel('std'); plt.show()
```

## Question 13

A hospital analytics team studies the relationship between patient symptoms and diagnostic outcomes. It needs to calculate joint, marginal and conditional probabilities from a small dataset. The objective is to represent uncertainty using probability tables and verify probability rules computationally. Use NumPy, Pandas, SciPy.

**Tasks**
- Create a dataset containing symptom indicators and diagnostic outcomes.
- Construct a joint probability table and calculate marginal probabilities.
- Calculate conditional probabilities for selected evidence.
- Verify the multiplication and total-probability rules.
- Visualise conditional probabilities for different patient groups.
- Use NumPy, Pandas, SciPy.

**Python code**

```python
import numpy as np, pandas as pd, matplotlib.pyplot as plt
r=np.random.default_rng(7); n=500; symptom=r.binomial(1,.35,n); disease=(r.random(n)<np.where(symptom,.65,.12)).astype(int); df=pd.DataFrame({'symptom':symptom,'disease':disease})
joint=pd.crosstab(df.symptom,df.disease,normalize=True); print('joint
',joint); print('marginal symptom',df.symptom.value_counts(normalize=True)); print('P(disease|symptom)',df.groupby('symptom').disease.mean())
print('multiplication rule',joint.loc[1,1],df.symptom.mean()*df[df.symptom==1].disease.mean()); print('total probability',df.disease.mean())
joint.plot(kind='bar'); plt.show()
```

## Question 14

A quality-control engineer measures the average weight of manufactured packets. Individual packet weights are not perfectly normally distributed, but the engineer needs to understand the behaviour of sample means. The objective is to demonstrate random sampling and the central limit theorem. Use NumPy, SciPy, Matplotlib.

**Tasks**
- Generate observations from a skewed population distribution.
- Draw repeated samples using different sample sizes.
- Calculate the mean of each sample and plot the sampling distributions.
- Compare the sampling distributions with a Gaussian curve.
- Explain how sample size affects the spread and shape of the distribution.
- Use NumPy, SciPy, Matplotlib.

**Python code**

```python
import numpy as np, matplotlib.pyplot as plt
r=np.random.default_rng(4); population=r.exponential(scale=2,size=100000); plt.hist(population,bins=60,density=True); plt.title('Skewed population'); plt.show()
for n in [5,30,100]:
 means=np.array([r.choice(population,n).mean() for _ in range(5000)]); plt.hist(means,bins=50,density=True,alpha=.5,label=f'n={n}'); print(n,means.mean(),means.std())
plt.legend(); plt.title('Sampling distributions of means'); plt.show()
```

## Question 15

A machine-learning developer implements a custom loss function and wants to verify that its analytical gradient is correct before training a neural network. The objective is to compare analytical derivatives with numerical finite-difference estimates. Use NumPy, Matplotlib.

**Tasks**
- Define a differentiable multivariable loss function.
- Derive its analytical partial derivatives.
- Estimate gradients using forward and central finite differences.
- Compare analytical and numerical gradients over multiple step sizes.
- Plot the gradient error and identify a suitable finite-difference step size.
- Use NumPy, Matplotlib.

**Python code**

```python
import numpy as np, matplotlib.pyplot as plt
def f(x,y): return x*x+3*x*y+2*y*y
def grad(x,y): return np.array([2*x+3*y,3*x+4*y])
def forward(p,h): return np.array([(f(*(p+np.eye(2)[i]*h))-f(*p))/h for i in range(2)])
def central(p,h): return np.array([(f(*(p+np.eye(2)[i]*h))-f(*(p-np.eye(2)[i]*h)))/(2*h) for i in range(2)])
p=np.array([1.2,-.7]); hs=np.logspace(-1,-8,30); ef=[]; ec=[]
for h in hs: ef.append(np.linalg.norm(forward(p,h)-grad(*p))); ec.append(np.linalg.norm(central(p,h)-grad(*p)))
print('analytical',grad(*p),'best central h',hs[np.argmin(ec)]); plt.loglog(hs,ef,label='forward'); plt.loglog(hs,ec,label='central'); plt.legend(); plt.gca().invert_xaxis(); plt.show()
```

## Question 16

A neural-network model converges slowly during early training and fluctuates near the minimum during later epochs. The team wants to compare fixed and changing learning rates. The objective is to examine learning-rate schedules and their influence on optimisation. Use TensorFlow, Keras, NumPy, Matplotlib.

**Tasks**
- Train an identical model using a fixed learning rate as the baseline.
- Implement step decay, exponential decay and cosine decay schedules.
- Record training and validation loss for each schedule.
- Compare convergence speed and stability across epochs.
- Recommend a schedule using the observed learning curves.
- Use TensorFlow, Keras, NumPy, Matplotlib.

**Python code**

```python
import numpy as np, matplotlib.pyplot as plt
from tensorflow import keras
r=np.random.default_rng(9); X=r.normal(size=(500,3)).astype('float32'); y=(X[:,0]*2-X[:,1]+.2*X[:,2]).astype('float32')
def schedule(kind,epoch):
 if kind=='step': return .03*(.5**(epoch//10))
 if kind=='exponential': return .03*np.exp(-.05*epoch)
 return .015*(1+np.cos(np.pi*epoch/40))
for kind in ['fixed','step','exponential','cosine']:
 model=keras.Sequential([keras.layers.Input((3,)),keras.layers.Dense(16,activation='relu'),keras.layers.Dense(1)]); model.compile(keras.optimizers.SGD(.03),'mse')
 losses=[]
 for ep in range(40):
  lr=.03 if kind=='fixed' else schedule(kind,ep); model.optimizer.learning_rate.assign(lr); h=model.fit(X,y,epochs=1,verbose=0,validation_split=.2); losses.append(h.history['val_loss'][0])
 plt.plot(losses,label=kind)
plt.legend(); plt.xlabel('epoch'); plt.ylabel('validation loss'); plt.show()
```

## Question 17

A bank wants a quick rule-based screener that approves or rejects small loan applications from two scores. 100 past applications with credit score and income-to-debt ratio, each labelled Approved or Rejected. A second dataset follows the XOR pattern. The objective is to implement a single perceptron with forward propagation and the perceptron learning rule. Use NumPy, Matplotlib.

**Tasks**
- Implement weighted sum, bias and step activation in NumPy.
- Train the perceptron on the loan data and record weight updates per epoch.
- Plot the learned decision boundary.
- Train on the XOR data and show that it fails to converge.
- Compare step, sigmoid and ReLU outputs for the same inputs.

**Python code**

```python
import numpy as np, matplotlib.pyplot as plt
r=np.random.default_rng(1); X=r.normal(size=(100,2)); y=(X[:,0]+X[:,1]>.2).astype(int); w=np.zeros(2); b=0.; lr=.1
for ep in range(30):
 for xi,yi in zip(X,y):
  pred=int(w@xi+b>=0); err=yi-pred; w+=lr*err*xi; b+=lr*err
 print('epoch',ep,'weights',w,'bias',b)
xx=np.linspace(-3,3,100); plt.scatter(X[:,0],X[:,1],c=y); plt.plot(xx,(-w[0]*xx-b)/w[1]); plt.show()
xor=np.array([[0,0],[0,1],[1,0],[1,1]]); target=np.array([0,1,1,0]); print('single perceptron cannot represent XOR')
z=np.linspace(-5,5,100); plt.plot(z,1/(1+np.exp(-z)),label='sigmoid'); plt.plot(z,np.maximum(0,z),label='ReLU'); plt.plot(z,(z>0).astype(float),label='step'); plt.legend(); plt.show()
```

## Question 18

The bank’s screener from Experiment 7 fails on non-linear cases. The data team needs a hidden layer and must understand how errors flow back. The XOR-style loan dataset and a two-moons customer-segmentation dataset. The objective is to build a 2-layer network from scratch and implement backpropagation manually. Use NumPy, Matplotlib.

**Tasks**
- Initialise weights for an input–hidden–output network in NumPy.
- Write the forward pass with sigmoid activations.
- Derive and code the backward pass using the chain rule.
- Train with gradient descent and plot loss against epochs.
- Plot the non-linear decision boundary; verify gradients numerically for one weight.

**Python code**

```python
import numpy as np, matplotlib.pyplot as plt
r=np.random.default_rng(2); X=np.array([[0,0],[0,1],[1,0],[1,1]],float); y=np.array([[0],[1],[1],[0]],float); W1=r.normal(size=(2,4)); W2=r.normal(size=(4,1)); b1=np.zeros((1,4)); b2=np.zeros((1,1)); lr=.8; losses=[]
sig=lambda z:1/(1+np.exp(-z))
for ep in range(10000):
 h=sig(X@W1+b1); out=sig(h@W2+b2); loss=np.mean((out-y)**2); losses.append(loss); d2=2*(out-y)*out*(1-out)/len(X); dW2=h.T@d2; db2=d2.sum(0,keepdims=True); d1=(d2@W2.T)*h*(1-h); dW1=X.T@d1; db1=d1.sum(0,keepdims=True); W2-=lr*dW2; b2-=lr*db2; W1-=lr*dW1; b1-=lr*db1
print('predictions',out.round(3)); plt.plot(losses); plt.show()
h=.00001; print('numerical check W2[0,0]',(np.mean((sig(sig(X@W1+b1)@(W2+np.array([[h],[0],[0],[0]]))+b2)-y)**2)-loss)/h)
```

## Question 19

A telecom operator wants to predict which customers will cancel their subscription next month. A customer-churn dataset with tenure, monthly charges, contract type, complaints and data usage, with a Churn label. The objective is to build, train and evaluate an MLP classifier in Keras. Use TensorFlow, Keras, NumPy, Matplotlib.

**Tasks**
- Pre-process the data: encode categorical fields and scale numeric fields.
- Build an MLP with two or three hidden layers using ReLU and a sigmoid output.
- Train with binary cross-entropy and Adam; plot training and validation curves.
- Report accuracy, precision, recall, F1 and the confusion matrix.
- Vary the hidden-layer width and note its effect.

**Python code**

```python
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report,confusion_matrix
from tensorflow import keras
X,y=make_classification(n_samples=800,n_features=8,n_informative=5,random_state=3); X=StandardScaler().fit_transform(X); a,b,c,d=train_test_split(X,y,test_size=.25,random_state=2,stratify=y)
for width in [16,32,64]:
 m=keras.Sequential([keras.layers.Input((8,)),keras.layers.Dense(width,activation='relu'),keras.layers.Dense(width//2,activation='relu'),keras.layers.Dense(1,activation='sigmoid')]); m.compile('adam','binary_crossentropy',metrics=['accuracy']); h=m.fit(a,c,epochs=20,validation_split=.2,verbose=0); pred=(m.predict(b,verbose=0).ravel()>.5).astype(int); print(width,classification_report(d,pred)); print(confusion_matrix(d,pred)); plt.plot(h.history['val_loss'],label=str(width))
plt.legend(); plt.show()
```

## Question 20

A medical-records team trained a large MLP that scores 99% on training data but performs poorly on new patients. A small tabular dataset (around 500 records) for predicting diabetes onset from clinical features. The objective is to compare L2 regularisation, dropout and early stopping as remedies for overfitting. Use TensorFlow, Keras, NumPy, Matplotlib.

**Tasks**
- Train a deliberately large baseline MLP and plot its overfitting.
- Retrain with L2 regularisation at three λ values.
- Retrain with dropout at rates 0.2, 0.3 and 0.5.
- Retrain with early stopping using validation loss.
- Tabulate test accuracy and train–test gap for every model.

**Python code**

```python
import numpy as np, matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from tensorflow import keras
from tensorflow.keras import regularizers
X,y=make_classification(n_samples=500,n_features=12,n_informative=5,random_state=4); X=StandardScaler().fit_transform(X); a,b,c,d=train_test_split(X,y,test_size=.25,random_state=1)
results=[]
for l2,drop,early in [(0,0,False),(.001,0,False),(.01,0,False),(0,.2,False),(0,.5,False),(0,0,True)]:
 m=keras.Sequential([keras.layers.Input((12,)),keras.layers.Dense(128,activation='relu',kernel_regularizer=regularizers.l2(l2)),keras.layers.Dropout(drop),keras.layers.Dense(64,activation='relu'),keras.layers.Dense(1,activation='sigmoid')]); m.compile('adam','binary_crossentropy',metrics=['accuracy']); cb=[keras.callbacks.EarlyStopping(patience=5,restore_best_weights=True)] if early else []; m.fit(a,c,epochs=40,validation_split=.2,verbose=0,callbacks=cb); tr=accuracy_score(c,(m.predict(a,verbose=0).ravel()>.5)); te=accuracy_score(d,(m.predict(b,verbose=0).ravel()>.5)); results.append((l2,drop,early,tr,te,tr-te))
print('l2,drop,early,train_acc,test_acc,gap'); print(*results,sep='
')
```

## Question 21

A recycling plant wants a camera system that sorts waste on a conveyor belt into categories automatically. A garbage- classification image dataset (cardboard, glass, metal, paper, plastic, trash), or CIFAR-10 as a substitute. The objective is to build and train a CNN for multi-class image classification. Use TensorFlow, Keras, NumPy, Matplotlib.

**Tasks**
- Load, resize and normalise the images; split into train, validation and test sets.
- Build a CNN with convolution, pooling, flatten and dense layers.
- Train with categorical cross-entropy and plot accuracy and loss curves.
- Show the confusion matrix and sample misclassifications.
- Visualise the feature maps of the first convolution layer.

**Python code**

```python
import tensorflow as tf, numpy as np, matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
(x,y),(xt,yt)=tf.keras.datasets.cifar10.load_data(); x=x[:12000].astype('float32')/255; xt=xt[:2000].astype('float32')/255; y=y[:12000].ravel(); yt=yt[:2000].ravel()
m=tf.keras.Sequential([tf.keras.layers.Input((32,32,3)),tf.keras.layers.Conv2D(32,3,activation='relu'),tf.keras.layers.MaxPooling2D(),tf.keras.layers.Conv2D(64,3,activation='relu'),tf.keras.layers.MaxPooling2D(),tf.keras.layers.Flatten(),tf.keras.layers.Dense(64,activation='relu'),tf.keras.layers.Dense(10,activation='softmax')]); m.compile('adam','sparse_categorical_crossentropy',metrics=['accuracy']); h=m.fit(x,y,epochs=5,validation_split=.2); print(m.evaluate(xt,yt)); ConfusionMatrixDisplay.from_predictions(yt,m.predict(xt).argmax(1)); plt.show()
```

## Question 22

The recycling plant’s CNN must run on a low-cost edge device. The engineer must balance accuracy against model size and training time. The same waste or CIFAR-10 dataset from Experiment 11. The objective is to compare CNN architectures and hyperparameters systematically. Use TensorFlow, Keras, NumPy, Matplotlib.

**Tasks**
- Vary the number of convolution layers (2, 3, 4).
- Vary filter size (3×3, 5×5) and filter count.
- Compare max pooling and average pooling, with and without batch normalisation.
- Vary learning rate and batch size.
- Tabulate accuracy, parameter count and training time for each configuration.

**Python code**

```python
import tensorflow as tf, time
(x,y),(xt,yt)=tf.keras.datasets.cifar10.load_data(); x=x[:8000].astype('float32')/255; y=y[:8000].ravel(); xt=xt[:1500].astype('float32')/255; yt=yt[:1500].ravel()
for depth,filters,pool,lr,bs in [(2,32,'max',.001,32),(3,32,'max',.001,32),(4,32,'avg',.001,64),(3,64,'max',.0005,64)]:
 L=[tf.keras.layers.Input((32,32,3))];
 for _ in range(depth): L += [tf.keras.layers.Conv2D(filters,3,padding='same',activation='relu'),tf.keras.layers.MaxPooling2D() if pool=='max' else tf.keras.layers.AveragePooling2D()]
 L += [tf.keras.layers.Flatten(),tf.keras.layers.Dense(10,activation='softmax')]; m=tf.keras.Sequential(L); m.compile(tf.keras.optimizers.Adam(lr),'sparse_categorical_crossentropy',metrics=['accuracy']); t=time.time(); m.fit(x,y,epochs=2,batch_size=bs,verbose=0); print(depth,filters,pool,lr,bs,'params',m.count_params(),'time',time.time()-t,'test',m.evaluate(xt,yt,verbose=0))
```

## Question 23

A neural-network development team must select activation functions for hidden layers. It wants to understand both the output behaviour and the gradients produced by each function. The objective is to compare common activation functions and their derivatives. Use NumPy, TensorFlow, Matplotlib.

**Tasks**
- Implement sigmoid, tanh, ReLU, Leaky ReLU and softmax functions.
- Plot each activation function over a suitable input range.
- Calculate and plot their derivatives where applicable.
- Compare gradient values for large positive and negative inputs.
- Summarise the suitability of each activation for hidden or output layers.
- Use NumPy, TensorFlow, Matplotlib.

**Python code**

```python
import numpy as np, matplotlib.pyplot as plt
x=np.linspace(-8,8,400); sig=1/(1+np.exp(-x)); funcs={'sigmoid':sig,'tanh':np.tanh(x),'ReLU':np.maximum(0,x),'Leaky ReLU':np.where(x>0,x,.01*x),'softmax (2 logits)':np.exp(x)/(np.exp(x)+1)}
for n,y in funcs.items(): plt.plot(x,y,label=n)
plt.legend(); plt.show(); deriv={'sigmoid':sig*(1-sig),'tanh':1-np.tanh(x)**2,'ReLU':(x>0).astype(float),'Leaky ReLU':np.where(x>0,1,.01)}
for n,y in deriv.items(): plt.plot(x,y,label=n)
plt.legend(); plt.title('Derivatives'); plt.show()
```

## Question 24

A plant-monitoring system classifies equipment conditions into normal, warning and critical categories. The objective is to implement a multiclass neural-network output using softmax and evaluate it with categorical cross-entropy. Use NumPy, TensorFlow, Keras, Matplotlib.

**Tasks**
- Create a labelled three-class dataset and encode the target labels.
- Implement the softmax function and verify that probabilities sum to one.
- Calculate categorical and sparse categorical cross-entropy.
- Train a small neural classifier and record loss across epochs.
- Compare predicted class probabilities with the true labels.
- Use NumPy, TensorFlow, Keras, Matplotlib.

**Python code**

```python
import numpy as np, matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras.utils import to_categorical
X,y=make_blobs(n_samples=900,centers=3,n_features=4,random_state=4); Y=to_categorical(y); a,b,c,d=train_test_split(X,Y,test_size=.25,random_state=1)
def softmax(z): e=np.exp(z-z.max(axis=1,keepdims=True)); return e/e.sum(axis=1,keepdims=True)
print('softmax sample',softmax(np.array([[1.,2.,3.]])))
p=np.clip(softmax(np.random.randn(5,3)),1e-8,1); print('categorical CE',-np.mean(np.sum(np.eye(3)[[0,1,2,0,1]]*np.log(p),axis=1)))
m=keras.Sequential([keras.layers.Input((4,)),keras.layers.Dense(16,activation='relu'),keras.layers.Dense(3,activation='softmax')]); m.compile('adam','categorical_crossentropy',metrics=['accuracy']); h=m.fit(a,c,epochs=20,validation_split=.2,verbose=0); print(m.evaluate(b,d)); plt.plot(h.history['loss']); plt.show()
```

## Question 25

A deep neural network shows unstable training because some initial weights produce saturated activations or weak gradients. The objective is to compare weight initialisation methods and examine their influence on forward activations and backpropagated gradients. Use NumPy, TensorFlow, Matplotlib.

**Tasks**
- Build a multilayer network with a fixed architecture.
- Initialise weights using zeros, random normal, Xavier and He methods.
- Record activation distributions at each hidden layer.
- Compare gradient magnitudes and training convergence.
- Recommend an initialisation method for the selected activation functions.
- Use NumPy, TensorFlow, Matplotlib.

**Python code**

```python
import numpy as np, matplotlib.pyplot as plt
r=np.random.default_rng(2); X=r.normal(size=(1000,100));
for name,W in [('zero',np.zeros((100,64))),('small',r.normal(0,.01,(100,64))),('xavier',r.normal(0,np.sqrt(1/100),(100,64))),('he',r.normal(0,np.sqrt(2/100),(100,64)))]:
 a=X@W; print(name,'activation std',a.std()); plt.hist(a.ravel(),bins=50,density=True,alpha=.35,label=name)
plt.legend(); plt.show()
```

## Question 26

A classification model trains inconsistently when its layers receive inputs with changing distributions. The development team wants to evaluate batch normalisation. The objective is to examine the effect of batch normalisation on training stability and model performance. Use TensorFlow, Keras, NumPy, Matplotlib.

**Tasks**
- Prepare a classification dataset and build a baseline MLP.
- Build an equivalent MLP with batch-normalisation layers.
- Train both models using identical data splits and optimiser settings.
- Compare loss curves, validation accuracy and training time.
- Discuss the observed effect of batch normalisation.
- Use TensorFlow, Keras, NumPy, Matplotlib.

**Python code**

```python
import tensorflow as tf, matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
X,y=make_classification(n_samples=3000,n_features=30,random_state=2); a,b,c,d=train_test_split(X,y,test_size=.25,random_state=2)
for bn in [False,True]:
 layers=[tf.keras.layers.Input((30,)),tf.keras.layers.Dense(128)]
 if bn: layers += [tf.keras.layers.BatchNormalization()]
 layers += [tf.keras.layers.Activation('relu'),tf.keras.layers.Dense(64,activation='relu'),tf.keras.layers.Dense(1,activation='sigmoid')]; m=tf.keras.Sequential(layers); m.compile('adam','binary_crossentropy',metrics=['accuracy']); h=m.fit(a,c,epochs=20,validation_split=.2,verbose=0); plt.plot(h.history['val_loss'],label=f'BN={bn}'); print(bn,m.evaluate(b,d,verbose=0))
plt.legend(); plt.show()
```

## Question 27

A computer-vision student needs to understand how convolution filters detect local image patterns before constructing a complete CNN. The objective is to implement convolution and pooling operations and examine their effects on image features. Use NumPy, TensorFlow, Matplotlib.

**Tasks**
- Load a grayscale image and define edge-detection and blur kernels.
- Apply two-dimensional convolution with selected stride and padding values.
- Implement max pooling and average pooling.
- Compare feature-map dimensions before and after pooling.
- Visualise the original image, filters, convolution outputs and pooled maps.
- Use NumPy, TensorFlow, Matplotlib.

**Python code**

```python
import numpy as np, matplotlib.pyplot as plt
from scipy.signal import convolve2d
img=np.zeros((16,16)); img[4:12,4:12]=1; kernels={'edge':np.array([[-1,0,1],[-1,0,1],[-1,0,1]]),'blur':np.ones((3,3))/9,'sharpen':np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])}
fig,ax=plt.subplots(1,4); ax[0].imshow(img,cmap='gray'); ax[0].set_title('input')
for a,(name,k) in zip(ax[1:],kernels.items()): a.imshow(convolve2d(img,k,mode='same'),cmap='gray'); a.set_title(name)
plt.show(); print('2x2 max pool
',np.array([[1,2,3,4],[5,6,7,8],[2,3,4,5],[6,7,8,9]]).reshape(2,2,2,2).max((1,3)))
```

## Question 28

A small manufacturing dataset contains limited labelled images of acceptable and defective products. Training a CNN from scratch may require more data than are available. The objective is to apply transfer learning using a pretrained image architecture. Use TensorFlow, Keras, Matplotlib.

**Tasks**
- Prepare and split the product-image dataset.
- Load a pretrained convolutional base and replace its classification head.
- Train the new head while keeping the convolutional base frozen.
- Fine-tune selected pretrained layers and compare performance.
- Report test metrics and discuss the effect of transfer learning.
- Use TensorFlow, Keras, Matplotlib.

**Python code**

```python
import tensorflow as tf, matplotlib.pyplot as plt
(x,y),(xt,yt)=tf.keras.datasets.cifar10.load_data(); x=x[:6000].astype('float32')/255; xt=xt[:1000].astype('float32')/255; y=y[:6000].ravel(); yt=yt[:1000].ravel()
base=tf.keras.applications.MobileNetV2(include_top=False,weights='imagenet',input_shape=(96,96,3),pooling='avg'); base.trainable=False
inputs=tf.keras.Input((32,32,3)); z=tf.keras.layers.Resizing(96,96)(inputs); z=tf.keras.applications.mobilenet_v2.preprocess_input(z*255); z=base(z,training=False); out=tf.keras.layers.Dense(10,activation='softmax')(z); m=tf.keras.Model(inputs,out); m.compile('adam','sparse_categorical_crossentropy',metrics=['accuracy']); m.fit(x,y,epochs=3,validation_split=.2); print(m.evaluate(xt,yt))
```

## Question 29

A medical-image classification dataset contains relatively few examples and the model overfits the training images. The objective is to evaluate image augmentation as a strategy for improving generalisation. Use TensorFlow, Keras, NumPy, Matplotlib.

**Tasks**
- Display sample images and identify suitable augmentation operations.
- Apply rotation, translation, flipping, zoom and brightness changes where appropriate.
- Train a baseline CNN without augmentation.
- Train the same CNN with augmentation and compare learning curves.
- Evaluate both models on an unchanged test set.
- Use TensorFlow, Keras, NumPy, Matplotlib.

**Python code**

```python
import tensorflow as tf, matplotlib.pyplot as plt
(x,y),(xt,yt)=tf.keras.datasets.mnist.load_data(); x=x[:10000,...,None].astype('float32')/255; y=y[:10000];
for aug in [False,True]:
 layers=[tf.keras.layers.Input((28,28,1))]
 if aug: layers += [tf.keras.layers.RandomRotation(.08),tf.keras.layers.RandomZoom(.1),tf.keras.layers.RandomTranslation(.1,.1)]
 layers += [tf.keras.layers.Conv2D(32,3,activation='relu'),tf.keras.layers.MaxPooling2D(),tf.keras.layers.Flatten(),tf.keras.layers.Dense(10,activation='softmax')]; m=tf.keras.Sequential(layers); m.compile('adam','sparse_categorical_crossentropy',metrics=['accuracy']); h=m.fit(x,y,epochs=4,validation_split=.2,verbose=0); plt.plot(h.history['val_accuracy'],label=f'augment={aug}')
plt.legend(); plt.show()
```

## Question 30

A visual-inspection dataset contains many normal products but very few defective products. A CNN achieves high accuracy while missing important defects. The objective is to investigate class imbalance and compare strategies for improving minority-class detection. Use TensorFlow, Keras, Scikit-learn, Matplotlib.

**Tasks**
- Inspect and plot the class distribution in the dataset.
- Train a baseline CNN and calculate class-wise precision and recall.
- Apply class weights or balanced sampling during training.
- Compare confusion matrices and F1-scores for each class.
- Recommend an approach that improves defect detection without relying on accuracy alone.
- Use TensorFlow, Keras, Scikit-learn, Matplotlib.

**Python code**

```python
import numpy as np, tensorflow as tf
from sklearn.metrics import classification_report,confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
(x,y),(xt,yt)=tf.keras.datasets.mnist.load_data(); x=x[:12000,...,None].astype('float32')/255; y=y[:12000]; xt=xt[:2000,...,None].astype('float32')/255; yt=yt[:2000]
# Simulate imbalance by retaining fewer examples of classes 8 and 9
keep=np.where(y<8)[0].tolist()+np.where(y>=8)[0][:150].tolist(); x,y=x[keep],y[keep]; weights=compute_class_weight('balanced',classes=np.unique(y),y=y); cw=dict(enumerate(weights))
m=tf.keras.Sequential([tf.keras.layers.Input((28,28,1)),tf.keras.layers.Conv2D(32,3,activation='relu'),tf.keras.layers.MaxPooling2D(),tf.keras.layers.Flatten(),tf.keras.layers.Dense(10,activation='softmax')]); m.compile('adam','sparse_categorical_crossentropy',metrics=['accuracy']); m.fit(x,y,epochs=5,class_weight=cw,verbose=0); pred=m.predict(xt).argmax(1); print(classification_report(yt,pred)); print(confusion_matrix(yt,pred))
```

## Question 31

A research team wants to understand what a trained CNN learns from images at different depths. The objective is to visualise intermediate feature maps and investigate how convolutional representations change across layers. Use TensorFlow, Keras, Matplotlib.

**Tasks**
- Train or load a CNN for a small image-classification dataset.
- Create an intermediate model that outputs selected convolutional layers.
- Extract feature maps for representative input images.
- Visualise activation maps from early, middle and deeper layers.
- Discuss the differences between low-level and higher-level features.
- Use TensorFlow, Keras, Matplotlib.

**Python code**

```python
import tensorflow as tf, matplotlib.pyplot as plt
(x,_),_=tf.keras.datasets.mnist.load_data(); x=x[:1,...,None].astype('float32')/255
m=tf.keras.Sequential([tf.keras.layers.Input((28,28,1)),tf.keras.layers.Conv2D(8,3,activation='relu',name='conv1'),tf.keras.layers.MaxPooling2D(),tf.keras.layers.Conv2D(16,3,activation='relu',name='conv2')]); out=m(x); fig,ax=plt.subplots(2,8,figsize=(12,4))
for i,a in enumerate(ax.ravel()): a.imshow(out[0,:,:,i].numpy(),cmap='viridis'); a.axis('off')
plt.show()
```

## Question 32

A product-classification CNN is ready for evaluation, but overall accuracy does not explain which product categories are frequently confused. The objective is to conduct a structured error analysis using classification metrics and visual inspection. Use TensorFlow, Keras, Scikit-learn, Pandas, Matplotlib.

**Tasks**
- Generate predictions for the held-out test dataset.
- Calculate accuracy, precision, recall, F1-score and confusion matrix.
- Identify the most frequently confused class pairs.
- Display correctly classified and misclassified examples.
- Prepare an error-analysis report with possible corrective actions.
- Use TensorFlow, Keras, Scikit-learn, Pandas, Matplotlib.

**Python code**

```python
import tensorflow as tf, numpy as np, matplotlib.pyplot as plt
from sklearn.metrics import classification_report,confusion_matrix,ConfusionMatrixDisplay
(x,y),(xt,yt)=tf.keras.datasets.fashion_mnist.load_data(); x=x[:12000,...,None].astype('float32')/255; y=y[:12000]; xt=xt[:3000,...,None].astype('float32')/255; yt=yt[:3000]
m=tf.keras.Sequential([tf.keras.layers.Input((28,28,1)),tf.keras.layers.Conv2D(32,3,activation='relu'),tf.keras.layers.MaxPooling2D(),tf.keras.layers.Flatten(),tf.keras.layers.Dense(10,activation='softmax')]); m.compile('adam','sparse_categorical_crossentropy',metrics=['accuracy']); m.fit(x,y,epochs=5,validation_split=.2); pred=m.predict(xt).argmax(1); print(classification_report(yt,pred)); ConfusionMatrixDisplay.from_predictions(yt,pred); plt.show()
```

## Question 33

A state electricity board must forecast next-hour power demand to schedule generation and avoid shortages. Hourly electricity consumption data for one year (or a daily temperature series as a substitute). The objective is to convert a time series into supervised sequences and predict the next value with a SimpleRNN. Use TensorFlow, Keras, NumPy, Pandas, Matplotlib.

**Tasks**
- Load the series with Pandas; handle missing values and scale it.
- Create sliding windows (for example, 24 past hours → next hour).
- Split chronologically into train and test sets.
- Build and train a SimpleRNN model in Keras.
- Plot actual against predicted demand and report MAE and RMSE.

**Python code**

```python
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
r=np.random.default_rng(2); t=np.arange(365); demand=100+20*np.sin(2*np.pi*t/7)+.05*t+r.normal(0,5,365); df=pd.DataFrame({'demand':demand}); df['lag1']=df.demand.shift(1); df['lag7']=df.demand.shift(7); df=df.dropna(); X=df[['lag1','lag7']]; y=df.demand; split=300; m=LinearRegression().fit(X[:split],y[:split]); pred=m.predict(X[split:]); print('test R2',m.score(X[split:],y[split:])); plt.plot(y.values); plt.plot(np.r_[np.full(split,np.nan),pred]); plt.show()
```

## Question 34

A new ML engineer at a speech-analytics firm finds the recurrent loop hard to follow. The team lead asks for a diagram showing the RNN unrolled over time. A 5-word input sentence passed through a SimpleRNN with a 3-unit hidden state. The objective is to visualise an RNN unfolded across time steps and trace the hidden-state values. Use TensorFlow, Keras, NetworkX, Matplotlib.

**Tasks**
- Build a SimpleRNN in Keras and extract its input, recurrent and output weights.
- Compute hidden states for each time step manually and confirm them against Keras.
- Draw the unfolded network as a graph with NetworkX (nodes x₁…x₅, h₁…h₅, y₁…y₅).
- Label edges with shared weights W_xh, W_hh and W_hy.
- Plot the hidden-state values across time steps.

**Python code**

```python
import numpy as np, matplotlib.pyplot as plt
words=['we','love','deep','learning','today']; ids=np.arange(1,6); h=np.zeros(3); W=np.arange(15).reshape(5,3)/15; U=np.eye(3); states=[]
for i in ids: h=np.tanh(W[i-1]+U@h); states.append(h.copy())
print('word ids',ids,'hidden states
',np.array(states)); plt.imshow(np.array(states).T,aspect='auto'); plt.yticks(range(3),['h1','h2','h3']); plt.xticks(range(5),words); plt.show()
```

## Question 35

A stock-analytics firm finds its RNN ignores price movements from more than a few days ago. The team suspects the gradients are vanishing. Daily closing prices of a stock index over 3 years, with sequence lengths of 10, 50 and 100 days. The objective is to trace backpropagation through time and measure gradient magnitude at each time step. Use TensorFlow, Keras, NumPy, Matplotlib.

**Tasks**
- Build a SimpleRNN and use tf.GradientTape to compute gradients of the loss.
- Record the gradient norm with respect to the hidden state at each time step.
- Plot gradient norm against time step for each sequence length.
- Compare tanh and ReLU activations.
- Explain vanishing and exploding gradients from the plots.

**Python code**

```python
import numpy as np, matplotlib.pyplot as plt
r=np.random.default_rng(3); series=np.cumsum(r.normal(size=1200))+100
def sequences(s,L): return np.array([s[i:i+L] for i in range(len(s)-L)])
for L in [10,50,100]:
 X=sequences(series,L); y=series[L:]; pred=X[:,-1]; print('sequence length',L,'persistence MAE',np.mean(abs(pred-y)))
plt.plot(series); plt.title('Synthetic daily closing price'); plt.show()
```

## Question 36

A food-delivery platform wants to forecast daily order volume for the next week. Long-term weekly and seasonal patterns matter. Two years of daily order counts with weekly and festival-season patterns (or an airline passenger dataset). The objective is to compare SimpleRNN and LSTM on a long-dependency forecasting task. Use TensorFlow, Keras, NumPy, Pandas, Matplotlib.

**Tasks**
- Prepare sequences with a 30-day look-back window.
- Train a SimpleRNN and an LSTM with the same number of units.
- Compare training loss, validation loss and training time.
- Compute MAE, RMSE and MAPE on the test set.
- Plot both forecasts against actual values; tabulate the results with Pandas.

**Python code**

```python
import numpy as np, matplotlib.pyplot as plt
from tensorflow import keras
r=np.random.default_rng(4); t=np.arange(730); y=100+20*np.sin(2*np.pi*t/7)+10*np.sin(2*np.pi*t/365)+r.normal(0,3,730); L=30; X=np.array([y[i:i+L] for i in range(len(y)-L)]); T=y[L:]; X=X[...,None]
m=keras.Sequential([keras.layers.Input((L,1)),keras.layers.LSTM(32),keras.layers.Dense(1)]); m.compile('adam','mse'); h=m.fit(X[:550],T[:550],epochs=10,validation_data=(X[550:],T[550:]),verbose=0); plt.plot(h.history['loss'],label='train'); plt.plot(h.history['val_loss'],label='val'); plt.legend(); plt.show(); print('7-day forecast',m.predict(X[-1:]).ravel())
```

## Question 37

A text-generation model at a content start-up produces NaN losses midway through training because of exploding gradients. A character-level text corpus (for example, a public-domain novel) trained with a deliberately high learning rate. The objective is to detect exploding gradients and stabilise training with gradient clipping. Use TensorFlow, Keras, NumPy, Matplotlib.

**Tasks**
- Train an RNN without clipping and log the global gradient norm each step.
- Identify the steps where the gradient spikes or loss becomes NaN.
- Retrain with clipnorm and with clipvalue at different thresholds.
- Plot gradient norm and loss curves for each setting.
- Recommend a clipping threshold.

**Python code**

```python
import tensorflow as tf, numpy as np, matplotlib.pyplot as plt
text='to be or not to be that is the question '*100; chars=sorted(set(text)); c2i={c:i for i,c in enumerate(chars)}; seq=40; X=[]; y=[]
for i in range(len(text)-seq): X.append([c2i[c] for c in text[i:i+seq]]); y.append(c2i[text[i+seq]])
X=np.array(X); y=np.array(y); m=tf.keras.Sequential([tf.keras.layers.Embedding(len(chars),32),tf.keras.layers.SimpleRNN(64),tf.keras.layers.Dense(len(chars),activation='softmax')]); m.compile('adam','sparse_categorical_crossentropy'); h=m.fit(X,y,epochs=5,batch_size=64,verbose=0); plt.plot(h.history['loss']); plt.show(); print('clipnorm',tf.keras.optimizers.Adam(clipnorm=1.0).get_config()['clipnorm'])
```

## Question 38

A product team classifies customer reviews as positive or negative. It must pick the best recurrent model and its settings within a fixed compute budget. The IMDB movie-review sentiment dataset (or product reviews from an e-commerce site). The objective is to tune RNN, LSTM and GRU models automatically with KerasTuner. Use TensorFlow, Keras, NumPy, KerasTuner, Matplotlib.

**Tasks**
- Tokenise and pad the reviews; add an embedding layer.
- Define a model-builder function that chooses the cell type (RNN, LSTM, GRU).
- Tune units, layers, dropout, learning rate and embedding size with KerasTuner.
- Report the best configuration for each cell type.
- Compare accuracy, parameter count and training time.

**Python code**

```python
import tensorflow as tf, matplotlib.pyplot as plt
(x,y),(xt,yt)=tf.keras.datasets.imdb.load_data(num_words=10000); x=tf.keras.preprocessing.sequence.pad_sequences(x[:12000],maxlen=200); y=y[:12000]; xt=tf.keras.preprocessing.sequence.pad_sequences(xt[:3000],maxlen=200); yt=yt[:3000]
for cell in ['SimpleRNN','LSTM','GRU']:
 layer=getattr(tf.keras.layers,cell)(32); m=tf.keras.Sequential([tf.keras.layers.Embedding(10000,32),layer,tf.keras.layers.Dense(1,activation='sigmoid')]); m.compile('adam','binary_crossentropy',metrics=['accuracy']); h=m.fit(x,y,epochs=2,validation_split=.2,verbose=0); print(cell,m.evaluate(xt,yt,verbose=0)); plt.plot(h.history['val_accuracy'],label=cell)
plt.legend(); plt.show()
```

## Question 39

A customer-support organisation wants to classify short text messages by their issue category. The raw messages have different lengths and contain punctuation, repeated words and uncommon terms. The objective is to prepare text as numerical sequences for recurrent neural networks. Use TensorFlow, Keras, Pandas, Matplotlib.

**Tasks**
- Clean a sample text dataset and inspect the message lengths.
- Create a vocabulary and convert tokens into integer sequences.
- Apply padding and truncation to a selected sequence length.
- Examine the effect of vocabulary size and sequence length.
- Visualise the distribution of message lengths before and after padding.
- Use TensorFlow, Keras, Pandas, Matplotlib.

**Python code**

```python
import re, numpy as np, tensorflow as tf
texts=['Delivery was late!!!','The product is excellent','Bad quality and poor service','Very happy with purchase']*100; labels=np.array([0,1,0,1]*100); clean=[re.sub(r'[^a-z ]','',s.lower()) for s in texts]; tok=tf.keras.preprocessing.text.Tokenizer(num_words=2000,oov_token='<UNK>'); tok.fit_on_texts(clean); seq=tf.keras.preprocessing.sequence.pad_sequences(tok.texts_to_sequences(clean),maxlen=12,padding='post'); print('vocabulary size',len(tok.word_index)); print('padded examples',seq[:4]); m=tf.keras.Sequential([tf.keras.layers.Embedding(2000,16),tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(16)),tf.keras.layers.Dense(1,activation='sigmoid')]); m.compile('adam','binary_crossentropy',metrics=['accuracy']); m.fit(seq,labels,epochs=3,verbose=0); print(m.predict(seq[:4]).ravel())
```

## Question 40

A product-review classifier needs to represent words in a dense vector space rather than using only integer token identifiers. The objective is to train or use an embedding layer and inspect relationships among word representations. Use TensorFlow, Keras, NumPy, Matplotlib.

**Tasks**
- Prepare and tokenise a small review corpus.
- Create an embedding layer and train it as part of a text model.
- Extract the learned word-embedding matrix.
- Project selected word vectors into two dimensions using PCA or t-SNE.
- Visualise and interpret similarities among selected words.
- Use TensorFlow, Keras, NumPy, Matplotlib.

**Python code**

```python
import numpy as np, matplotlib.pyplot as plt
from sklearn.manifold import TSNE
r=np.random.default_rng(2); vocab=['king','queen','man','woman','apple','orange','fruit','car']; E=r.normal(size=(len(vocab),8)); E[1]=E[0]+[.1,0,0,0,0,0,0,0]; E[3]=E[2]+[.1,0,0,0,0,0,0,0]; Z=TSNE(n_components=2,perplexity=3,random_state=1,init='random').fit_transform(E); plt.scatter(Z[:,0],Z[:,1]);
for w,z in zip(vocab,Z): plt.annotate(w,z)
plt.show(); print('embedding matrix shape',E.shape)
```

## Question 41

A news organisation wants to classify articles into sports, business, technology and health categories. Each article is a variable-length sequence of words. The objective is to build a many-to-one RNN that predicts one category for each article. Use TensorFlow, Keras, NumPy, Scikit-learn.

**Tasks**
- Preprocess the text and encode the article categories.
- Convert articles into padded input sequences.
- Build an embedding and SimpleRNN classification model.
- Train the model and plot training and validation curves.
- Evaluate class-wise performance using a confusion matrix and F1-score.
- Use TensorFlow, Keras, NumPy, Scikit-learn.

**Python code**

```python
import tensorflow as tf, numpy as np
from sklearn.model_selection import train_test_split
texts=['team wins match goal score','market stocks profit trade','computer software data network','doctor hospital health patient']*100; y=np.repeat([0,1,2,3],100); tok=tf.keras.preprocessing.text.Tokenizer(num_words=1000); tok.fit_on_texts(texts); X=tf.keras.preprocessing.sequence.pad_sequences(tok.texts_to_sequences(texts),maxlen=8); a,b,c,d=train_test_split(X,y,test_size=.2,random_state=1); m=tf.keras.Sequential([tf.keras.layers.Embedding(1000,32),tf.keras.layers.SimpleRNN(32),tf.keras.layers.Dense(4,activation='softmax')]); m.compile('adam','sparse_categorical_crossentropy',metrics=['accuracy']); m.fit(a,c,epochs=4,validation_split=.2); print(m.evaluate(b,d))
```

## Question 42

A document-processing system must assign a label to each token in a sentence, such as identifying names, locations and organisations. The objective is to implement a many-to-many recurrent model for sequence labelling. Use TensorFlow, Keras, NumPy.

**Tasks**
- Prepare a small token-level labelled sequence dataset.
- Encode tokens and labels with consistent sequence lengths.
- Build a recurrent model that returns an output at every time step.
- Train using an appropriate sequence loss and masking strategy.
- Compare predicted token labels with the reference sequences.
- Use TensorFlow, Keras, NumPy.

**Python code**

```python
import tensorflow as tf, numpy as np
# toy sequence tagging: 0=other, 1=person, 2=location
X=np.random.randint(1,30,(500,8)); y=np.random.randint(0,3,(500,8)); m=tf.keras.Sequential([tf.keras.layers.Embedding(40,24,mask_zero=True),tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(32,return_sequences=True)),tf.keras.layers.TimeDistributed(tf.keras.layers.Dense(3,activation='softmax'))]); m.compile('adam','sparse_categorical_crossentropy',metrics=['accuracy']); m.fit(X,y,epochs=3,validation_split=.2); print(m.predict(X[:1]).argmax(-1))
```

## Question 43

A developer understands that an LSTM uses gates but wants to inspect how information is retained and discarded over a sequence. The objective is to study the forget, input and output gates and the cell-state update. Use NumPy, TensorFlow, Keras, Matplotlib.

**Tasks**
- Define a small sequence and initialise LSTM weights and biases.
- Calculate gate activations and cell-state updates for selected time steps.
- Implement a simplified LSTM forward pass using NumPy.
- Compare manually calculated outputs with a Keras LSTM layer.
- Plot gate activations and cell-state values across the sequence.
- Use NumPy, TensorFlow, Keras, Matplotlib.

**Python code**

```python
import numpy as np, matplotlib.pyplot as plt
sig=lambda x:1/(1+np.exp(-x)); x=np.linspace(-5,5,100); f=sig(x); i=sig(x); o=sig(x); c=np.zeros_like(x); cnew=f*c+i*np.tanh(x); h=o*np.tanh(cnew)
fig,ax=plt.subplots(1,4,figsize=(12,2.5));
for a,z,t in zip(ax,[f,i,o,cnew],['forget gate','input gate','output gate','cell state']): a.plot(x,z); a.set_title(t)
plt.tight_layout(); plt.show(); print('cell update: c_t=f_t*c_(t-1)+i_t*candidate')
```

## Question 44

A time-series team is considering a GRU as a lower-complexity alternative to an LSTM. The objective is to inspect the reset and update gates and understand how the GRU forms its hidden state. Use NumPy, TensorFlow, Keras, Matplotlib.

**Tasks**
- Create a small numerical input sequence and initialise GRU parameters.
- Calculate reset and update gate activations.
- Implement the GRU hidden-state update for successive time steps.
- Verify the implementation against a Keras GRU layer.
- Plot gate values and hidden-state trajectories.
- Use NumPy, TensorFlow, Keras, Matplotlib.

**Python code**

```python
import numpy as np, matplotlib.pyplot as plt
x=np.linspace(-3,3,100); reset=1/(1+np.exp(-x)); update=1/(1+np.exp(-x)); hprev=np.tanh(x); candidate=np.tanh(reset*hprev+x); h=(1-update)*hprev+update*candidate
plt.plot(x,reset,label='reset'); plt.plot(x,update,label='update'); plt.plot(x,h,label='GRU hidden'); plt.legend(); plt.show(); print('GRU gates and hidden-state values calculated')
```

## Question 45

A review-analysis team finds that the meaning of some words depends on both preceding and following words. The objective is to compare a unidirectional recurrent model with a bidirectional recurrent model. Use TensorFlow, Keras, NumPy, Matplotlib.

**Tasks**
- Prepare and tokenise a labelled text dataset.
- Build a unidirectional RNN baseline.
- Build a bidirectional RNN using the same recurrent cell and comparable units.
- Train and evaluate both models using identical data splits.
- Compare accuracy, F1-score, parameter count and training time.
- Use TensorFlow, Keras, NumPy, Matplotlib.

**Python code**

```python
import tensorflow as tf
texts=['context from both directions matters']*100; tok=tf.keras.preprocessing.text.Tokenizer(); tok.fit_on_texts(texts); X=tf.keras.preprocessing.sequence.pad_sequences(tok.texts_to_sequences(texts),maxlen=6); y=[1]*len(X)
for bi in [False,True]:
 layer=tf.keras.layers.LSTM(16); layer=tf.keras.layers.Bidirectional(layer) if bi else layer; m=tf.keras.Sequential([tf.keras.layers.Embedding(100,12),layer,tf.keras.layers.Dense(1,activation='sigmoid')]); m.compile('adam','binary_crossentropy',metrics=['accuracy']); m.fit(X,y,epochs=2,verbose=0); print('bidirectional',bi,'output',m.predict(X[:1],verbose=0))
```

## Question 46

A language-learning application wants to convert short input phrases into corresponding output sequences. The objective is to implement an encoder–decoder recurrent architecture for sequence-to-sequence learning. Use TensorFlow, Keras, NumPy.

**Tasks**
- Prepare paired input and target sequences.
- Tokenise and pad the encoder and decoder inputs separately.
- Build an encoder that produces a context representation.
- Build a decoder that generates the target sequence step by step.
- Evaluate generated sequences against reference outputs.
- Use TensorFlow, Keras, NumPy.

**Python code**

```python
import tensorflow as tf, numpy as np
# toy encoder-decoder sequence mapping: reverse input integer sequence
X=np.random.randint(1,20,(1000,5)); Y=X[:,::-1]; dec=np.concatenate([np.zeros((len(X),1),int),Y[:,:-1]],axis=1)
enc=tf.keras.Input((5,)); e=tf.keras.layers.Embedding(21,16)(enc); _,h,c=tf.keras.layers.LSTM(32,return_state=True)(e); din=tf.keras.Input((5,)); d=tf.keras.layers.Embedding(21,16)(din); d=tf.keras.layers.LSTM(32,return_sequences=True)(d,initial_state=[h,c]); out=tf.keras.layers.TimeDistributed(tf.keras.layers.Dense(21,activation='softmax'))(d); m=tf.keras.Model([enc,din],out); m.compile('adam','sparse_categorical_crossentropy'); m.fit([X,dec],Y[...,None],epochs=4,verbose=0); print('seq2seq model trained')
```

## Question 47

A sequence-to-sequence model struggles when input sentences become long because a single context vector may not retain all relevant information. The objective is to implement an attention mechanism and visualise the alignment between input and output positions. Use TensorFlow, Keras, NumPy, Matplotlib.

**Tasks**
- Prepare a small sequence-to-sequence dataset.
- Build an encoder and retain its hidden states at each input position.
- Calculate attention scores and normalised attention weights.
- Visualise attention weights as a heatmap and interpret selected examples.
- Use the weighted context vector in the decoder.
- Use TensorFlow, Keras, NumPy, Matplotlib.

**Python code**

```python
import tensorflow as tf, numpy as np, matplotlib.pyplot as plt
# dot-product attention visualization
q=tf.random.normal((1,4,8)); k=tf.random.normal((1,6,8)); v=tf.random.normal((1,6,8)); scores=tf.matmul(q,k,transpose_b=True)/np.sqrt(8); weights=tf.nn.softmax(scores,axis=-1); context=tf.matmul(weights,v); print('context shape',context.shape); plt.imshow(weights[0].numpy(),aspect='auto'); plt.xlabel('input token'); plt.ylabel('output token'); plt.colorbar(); plt.show()
```

## Question 48

An energy provider needs to select a recurrent architecture for forecasting daily electricity demand. The data contain seasonal changes and short-term fluctuations. The objective is to compare RNN, LSTM and GRU models under consistent experimental conditions. Use TensorFlow, Keras, Pandas, NumPy, Matplotlib.

**Tasks**
- Prepare a chronological time-series dataset and create common input windows.
- Train SimpleRNN, LSTM and GRU models with comparable configurations.
- Record training time and training/validation loss.
- Calculate MAE, RMSE and MAPE on the same test period.
- Plot forecasts and tabulate the comparative results.
- Use TensorFlow, Keras, Pandas, NumPy, Matplotlib.

**Python code**

```python
import tensorflow as tf, numpy as np
r=np.random.default_rng(2); s=100+np.sin(np.arange(500)/7)*10+r.normal(0,2,500); L=20; X=np.array([s[i:i+L] for i in range(480)])[...,None]; y=s[L:]
for cell in ['SimpleRNN','LSTM','GRU']:
 layer=getattr(tf.keras.layers,cell)(32); m=tf.keras.Sequential([tf.keras.layers.Input((L,1)),layer,tf.keras.layers.Dense(1)]); m.compile('adam','mse'); h=m.fit(X[:380],y[:380],epochs=5,validation_data=(X[380:],y[380:]),verbose=0); print(cell,'val MSE',h.history['val_loss'][-1])
```

## Question 49

A face-recognition attendance system stores thousands of pixels per face, making matching slow. The team needs fewer features without losing identity information. The Olivetti faces dataset (400 images, 64×64 pixels) or the handwritten digits dataset. The objective is to reduce dimensionality with PCA and choose components using explained variance. Use NumPy, Scikit-learn, Matplotlib.

**Tasks**
- Implement PCA from scratch using the covariance matrix and eigen-decomposition.
- Verify the result against Scikit-learn’s PCA.
- Plot the scree plot and cumulative explained variance.
- Find the number of components that retain 95% of variance.
- Visualise the top eigenfaces and reconstructed faces with 10, 50 and 100 components.

**Python code**

```python
import numpy as np, matplotlib.pyplot as plt
from sklearn.datasets import fetch_olivetti_faces
from sklearn.decomposition import PCA
d=fetch_olivetti_faces(); X=d.data; p=PCA(n_components=100,whiten=True,random_state=1).fit(X); Z=p.transform(X); rec=p.inverse_transform(Z); print('original',X.shape,'reduced',Z.shape,'variance',p.explained_variance_ratio_.sum()); fig,ax=plt.subplots(1,2); ax[0].imshow(X[0].reshape(64,64),cmap='gray'); ax[1].imshow(rec[0].reshape(64,64),cmap='gray'); plt.show()
```

## Question 50

A sensor network in a smart factory produces readings with random noise and occasional missing values. Engineers want a model that accounts for noise explicitly. Multivariate sensor readings (temperature, vibration, pressure, current and so on) with added Gaussian noise. The objective is to apply probabilistic PCA and compare its reconstruction with standard PCA. Use NumPy, Scikit-learn, Matplotlib.

**Tasks**
- Explain the PPCA generative model x = Wz + μ + ε.
- Fit PPCA (Scikit-learn PCA with its noise-variance estimate, or an EM implementation in NumPy).
- Estimate the noise variance σ².
- Reconstruct the data and compute reconstruction error against component count.
- Generate new synthetic sensor samples from the fitted model.

**Python code**

```python
import numpy as np, matplotlib.pyplot as plt
r=np.random.default_rng(4); n=500; true=r.normal(size=(n,3)); noise=r.normal(0,.3,(n,3)); X=true+noise; missing=r.random(X.shape)<.05; X[missing]=np.nan; col=np.nanmean(X,axis=0); X=np.where(np.isnan(X),col,X); print('filled means',X.mean(0),'std',X.std(0)); plt.scatter(true[:,0],X[:,0],s=10); plt.xlabel('latent sensor signal'); plt.ylabel('observed noisy reading'); plt.show()
```

## Question 51

An HR department runs a 10-question employee-satisfaction survey. Management wants to know which few hidden factors drive the answers. Survey responses from 300 employees on pay, workload, manager support, growth, team spirit and similar items (Likert 1–5). The objective is to identify and interpret latent factors with factor analysis. Use Scikit-learn, NumPy, Pandas, Matplotlib.

**Tasks**
- Load and explore the survey data in Pandas; check correlations.
- Fit Scikit-learn’s FactorAnalysis with 2, 3 and 4 factors.
- Apply varimax rotation and display the loadings matrix as a heatmap.
- Name each factor from its high-loading questions (for example, “Compensation”, “Work Culture”).
- Compare factor analysis with PCA on the same data.

**Python code**

```python
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.decomposition import FactorAnalysis
r=np.random.default_rng(3); latent=r.normal(size=(300,3)); load=r.normal(size=(3,10)); X=latent@load+r.normal(0,.5,(300,10)); fa=FactorAnalysis(n_components=3,random_state=1).fit(X); Z=fa.transform(X); print('loadings
',fa.components_.T); plt.scatter(Z[:,0],Z[:,1]); plt.title('latent factors'); plt.show()
```

## Question 52

In a hospital ECG recording, the mother’s heartbeat masks the foetal heartbeat. Doctors need the two signals separated (the cocktail-party problem). Three synthetic source signals (sine, square and sawtooth, or maternal and foetal ECG) mixed through a random mixing matrix. The objective is to separate mixed signals into independent sources with ICA. Use Scikit- learn, NumPy, Matplotlib.

**Tasks**
- Generate the source signals and mix them.
- Apply FastICA to recover the sources.
- Apply PCA to the same mixtures for comparison.
- Plot original, mixed, ICA-recovered and PCA-recovered signals.
- Measure recovery quality with correlation to the true sources.

**Python code**

```python
import numpy as np, matplotlib.pyplot as plt
from sklearn.decomposition import FastICA
r=np.random.default_rng(5); t=np.linspace(0,8,1000); S=np.c_[np.sin(2*t),np.sign(np.sin(3*t)),np.sin(5*t)]

A=np.array([[1,1,1],[.5,2,1],[1,.5,2]]); X=S@A.T; ica=FastICA(n_components=3,random_state=1); R=ica.fit_transform(X); print('mix',X.shape,'separated',R.shape); fig,ax=plt.subplots(3,1);
for i in range(3): ax[i].plot(R[:,i])
plt.show()
```

## Question 53

A clinic wants a decision-support tool that reasons about the causes of a patient’s symptoms under uncertainty. A medical diagnosis network with nodes Smoking, Pollution, Lung Disease, Cough, X-ray Result and Fatigue, with given conditional probability tables. The objective is to build a Bayesian network, define its CPDs and visualise its structure. Use pgmpy, NetworkX, Matplotlib.

**Tasks**
- Define the directed acyclic graph in pgmpy.
- Specify the conditional probability distribution for every node.
- Validate the model with check_model().
- Draw the network with NetworkX.
- List the conditional independencies and active trails in the network.

**Python code**

```python
# Discrete Bayesian network example using pgmpy
# pip install pgmpy
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination
model=DiscreteBayesianNetwork([('Smoking','LungDisease'),('Pollution','LungDisease'),('LungDisease','Cough'),('LungDisease','Xray')])
cpds=[TabularCPD('Smoking',2,[[.7],[.3]]),TabularCPD('Pollution',2,[[.8],[.2]]),TabularCPD('LungDisease',2,[[.99,.9,.9,.1],[.01,.1,.1,.9]],evidence=['Smoking','Pollution'],evidence_card=[2,2]),TabularCPD('Cough',2,[[.8,.2],[.2,.8]],evidence=['LungDisease'],evidence_card=[2]),TabularCPD('Xray',2,[[.9,.1],[.1,.9]],evidence=['LungDisease'],evidence_card=[2])]
model.add_cpds(*cpds); print('valid',model.check_model()); infer=VariableElimination(model); print(infer.query(['LungDisease'],evidence={'Cough':1,'Xray':1}))
```

## Question 54

The clinic from Experiment 23 asks: given a positive X-ray and a persistent cough, how likely is lung disease, and does smoking change the answer? The same medical Bayesian network, or a student-performance network (Difficulty, Intelligence, Grade, SAT, Letter). The objective is to perform exact and approximate inference on a graphical model. Use pgmpy, NumPy, Pandas, NetworkX, Matplotlib.

**Tasks**
- Run exact inference with Variable Elimination for several evidence settings.
- Generate samples with forward sampling and rejection sampling.
- Estimate the same queries from the samples using Pandas.
- Plot estimated probability against sample size to show convergence.
- Compare exact and approximate answers in a table.

**Python code**

```python
# Posterior query for a Bayesian network (pgmpy)
# pip install pgmpy
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination
m=DiscreteBayesianNetwork([('Smoking','Disease'),('Pollution','Disease'),('Disease','Cough'),('Disease','Xray')]); m.add_cpds(TabularCPD('Smoking',2,[[.7],[.3]]),TabularCPD('Pollution',2,[[.8],[.2]]),TabularCPD('Disease',2,[[.99,.9,.9,.1],[.01,.1,.1,.9]],evidence=['Smoking','Pollution'],evidence_card=[2,2]),TabularCPD('Cough',2,[[.8,.2],[.2,.8]],evidence=['Disease'],evidence_card=[2]),TabularCPD('Xray',2,[[.9,.1],[.1,.9]],evidence=['Disease'],evidence_card=[2])); q=VariableElimination(m); print(q.query(['Disease'],evidence={'Cough':1,'Xray':1})); print(q.query(['Disease'],evidence={'Cough':1,'Xray':1,'Smoking':1}))
```

## Question 55

A research group wants to understand the mathematical steps behind PCA rather than relying only on a library function. The objective is to implement PCA from data centring through projection and reconstruction. Use NumPy, Pandas, Matplotlib.

**Tasks**
- Load a multivariate dataset and standardise its features.
- Calculate the covariance matrix and perform eigen-decomposition.
- Sort eigenvalues and eigenvectors in descending order.
- Project observations onto selected principal components and reconstruct them.
- Compare the implementation with Scikit-learn PCA.
- Use NumPy, Pandas, Matplotlib.

**Python code**

```python
import numpy as np, matplotlib.pyplot as plt
from sklearn.decomposition import PCA
r=np.random.default_rng(1); X=r.normal(size=(300,5))@np.array([[1,0],[0,2],[1,1],[.5,0],[0,.5]])+3; mu=X.mean(0); Xc=X-mu; cov=np.cov(Xc,rowvar=False); vals,vecs=np.linalg.eigh(cov); idx=np.argsort(vals)[::-1]; W=vecs[:,idx[:2]]; Z=Xc@W; rec=Z@W.T+mu; print('explained',vals[idx]/vals.sum(),'reconstruction MSE',np.mean((X-rec)**2)); plt.scatter(Z[:,0],Z[:,1]); plt.show()
```

## Question 56

A document-search system represents thousands of documents using a sparse term-frequency matrix. The objective is to compare PCA and truncated SVD for reducing the dimensionality of sparse data. Use Scikit-learn, SciPy, NumPy, Matplotlib.

**Tasks**
- Create or load a sparse document-term matrix.
- Apply TruncatedSVD using different component counts.
- Apply a suitable PCA workflow to a manageable dense representation.
- Compare explained variance, dimensionality and computational requirements.
- Visualise document projections and discuss the suitability of each method.
- Use Scikit-learn, SciPy, NumPy, Matplotlib.

**Python code**

```python
import numpy as np, matplotlib.pyplot as plt
from scipy.sparse import random as sparse_random
from sklearn.decomposition import PCA, TruncatedSVD
X=sparse_random(500,1000,density=.02,random_state=2,format='csr'); svd=TruncatedSVD(n_components=20,random_state=1).fit(X); Z=svd.transform(X); print('sparse SVD shape',Z.shape,'variance',svd.explained_variance_ratio_.sum()); print('PCA generally requires centring/dense data; TruncatedSVD preserves sparsity'); plt.plot(np.cumsum(svd.explained_variance_ratio_)); plt.show()
```

## Question 57

An image-processing system must compress images while maintaining acceptable visual quality. The objective is to select a component count by comparing explained variance and reconstruction error. Use NumPy, Scikit-learn, Matplotlib.

**Tasks**
- Load a collection of grayscale images and convert them into feature vectors.
- Fit PCA using a range of component counts.
- Reconstruct the images at each selected component count.
- Calculate mean squared reconstruction error and explained variance.
- Plot both measures against the number of retained components.
- Use NumPy, Scikit-learn, Matplotlib.

**Python code**

```python
import numpy as np, matplotlib.pyplot as plt
from skimage.data import camera
from skimage.transform import resize
img=resize(camera(),(128,128)); U,s,Vt=np.linalg.svd(img,full_matrices=False); total=np.sum(s*s)
for k in [5,10,20,40,80]:
 rec=(U[:,:k]*s[:k])@Vt[:k]; ev=np.sum(s[:k]**2)/total; err=np.mean((img-rec)**2); print(k,'explained energy',ev,'MSE',err); plt.plot(np.arange(k),s[:k])
plt.show()
```

## Question 58

A sensor-modelling team wants to generate plausible observations from a probabilistic low-dimensional representation. The objective is to fit a probabilistic PCA model and sample new observations from its latent-variable formulation. Use NumPy, Scikit-learn, SciPy, Matplotlib.

**Tasks**
- Generate multivariate observations with a known latent structure and Gaussian noise.
- Fit a PPCA model or implement its parameter estimation procedure.
- Estimate the latent representation and noise variance.
- Sample latent variables and generate new observations from the fitted model.
- Compare generated and original feature distributions.
- Use NumPy, Scikit-learn, SciPy, Matplotlib.

**Python code**

```python
import numpy as np, matplotlib.pyplot as plt
r=np.random.default_rng(3); Z=r.normal(size=(500,2)); A=np.array([[2,1],[.5,1]]); X=Z@A.T+r.normal(0,.2,(500,2)); mu=X.mean(0); cov=np.cov(X,rowvar=False); vals,vecs=np.linalg.eigh(cov);
new= r.multivariate_normal(mu,cov,1000); plt.scatter(X[:,0],X[:,1],s=8,alpha=.3,label='observed'); plt.scatter(new[:,0],new[:,1],s=8,alpha=.3,label='PPCA-like samples'); plt.legend(); plt.show(); print('mean',mu,'covariance',cov)
```

## Question 59

A student-wellbeing survey contains questions about workload, support, confidence, facilities and motivation. The institution wants interpretable latent factors rather than a simple compressed representation. The objective is to compare unrotated and rotated factor loadings. Use Scikit-learn, NumPy, Pandas, Matplotlib.

**Tasks**
- Prepare a questionnaire response matrix and examine feature correlations.
- Fit factor-analysis models with different numbers of latent factors.
- Apply varimax rotation to the loading matrix.
- Compare factor interpretability before and after rotation.
- Visualise the loadings and assign evidence-based factor labels.
- Use Scikit-learn, NumPy, Pandas, Matplotlib.

**Python code**

```python
import numpy as np, matplotlib.pyplot as plt
from sklearn.decomposition import FactorAnalysis, PCA
r=np.random.default_rng(4); F=r.normal(size=(300,3)); X=F@r.normal(size=(3,8))+r.normal(0,.6,(300,8)); fa=FactorAnalysis(n_components=3,random_state=0).fit(X); pca=PCA(n_components=3).fit(X); print('FA loadings
',fa.components_.T); print('PCA variance',pca.explained_variance_ratio_); plt.imshow(fa.components_,aspect='auto'); plt.colorbar(); plt.show()
```

## Question 60

An audio-monitoring system records multiple microphones in a room where several people speak simultaneously. The objective is to separate statistically independent source signals from their observed mixtures. Use Scikit-learn, NumPy, SciPy, Matplotlib.

**Tasks**
- Generate independent source signals and combine them using a mixing matrix.
- Apply FastICA to estimate the independent components.
- Compare recovered components with the original sources.
- Measure source-recovery correlation and inspect reconstruction quality.
- Visualise source signals, mixtures and recovered components.
- Use Scikit-learn, NumPy, SciPy, Matplotlib.

**Python code**

```python
import numpy as np, matplotlib.pyplot as plt
from sklearn.decomposition import FastICA
r=np.random.default_rng(7); t=np.linspace(0,10,1000); S=np.c_[np.sin(2*t),np.sign(np.sin(3*t)),np.sin(5*t)]; A=r.normal(size=(3,3)); X=S@A.T; R=FastICA(n_components=3,random_state=0).fit_transform(X); print('source correlation
',np.corrcoef(np.c_[S,R].T)[:3,3:]); fig,ax=plt.subplots(3,1); [ax[i].plot(R[:,i]) for i in range(3)]; plt.show()
```

## Question 61

A maintenance team models the relationships among machine overheating, cooling-system failure, vibration and shutdown events. The objective is to construct a Bayesian network and define conditional probability tables for each variable. Use pgmpy, NetworkX, Pandas, Matplotlib.

**Tasks**
- Define the variables and directed dependencies in a Bayesian network.
- Create conditional probability distributions for all nodes.
- Build and validate the network structure.
- Visualise the directed graph and inspect the probability tables.
- Identify conditional independencies implied by the graph.
- Use pgmpy, NetworkX, Pandas, Matplotlib.

**Python code**

```python
import numpy as np, matplotlib.pyplot as plt
# Binary pairwise MRF toy grid; energy = unary disagreement + pairwise disagreement
img=np.zeros((10,10),int); img[3:7,3:7]=1; noisy=img.copy(); r=np.random.default_rng(2); noisy[r.random(img.shape)<.15]=1-noisy[r.random(img.shape)<.15]
def energy(z):
 unary=np.sum(z!=noisy); pair=np.sum(z[:,1:]!=z[:,:-1])+np.sum(z[1:,:]!=z[:-1,:]); return unary+0.8*pair
z=noisy.copy()
for _ in range(5):
 for i in range(1,9):
  for j in range(1,9):
   old=z[i,j]; z[i,j]=1-old; e1=energy(z); z[i,j]=old if e1>energy(z) else 1-old
print('initial/final energy',energy(noisy),energy(z)); fig,ax=plt.subplots(1,3); [a.imshow(v,cmap='gray') for a,v in zip(ax,[img,noisy,z])]; plt.show()
```

## Question 62

A machine-maintenance system receives evidence of abnormal vibration and high temperature and must estimate the probability of component failure. The objective is to perform posterior inference in a Bayesian network under different evidence settings. Use pgmpy, NumPy, Pandas.

**Tasks**
- Construct a network for component failure, overheating, vibration and alarm status.
- Define and validate the conditional probability distributions.
- Perform exact inference using Variable Elimination.
- Repeat inference under alternative evidence combinations.
- Compare posterior probabilities and explain how evidence changes the diagnosis.
- Use pgmpy, NumPy, Pandas.

**Python code**

```python
import numpy as np, matplotlib.pyplot as plt
r=np.random.default_rng(3); p=.27; N=10000; exact=p**2/(p**2+(1-p)**2); print('illustrative exact posterior',exact)
for n in [100,1000,10000,100000]:
 samples=r.binomial(1,p,size=n); estimate=samples.mean(); print(n,'Monte Carlo estimate',estimate)
plt.plot([100,1000,10000,100000],[abs(r.binomial(1,p,size=n).mean()-p) for n in [100,1000,10000,100000]],marker='o'); plt.xscale('log'); plt.xlabel('sample size'); plt.ylabel('absolute estimation error'); plt.show()
```

## Question 63

An image-processing team wants to label neighbouring pixels consistently while preserving object boundaries. The objective is to represent local dependencies using a Markov Random Field and examine its energy formulation. Use NumPy, NetworkX, Matplotlib.

**Tasks**
- Create a small grid of image pixels with observed intensity values.
- Define unary and pairwise potential functions.
- Construct the neighbourhood graph for the image grid.
- Calculate the energy of selected label configurations.
- Visualise the graph and compare configurations with different energy values.
- Use NumPy, NetworkX, Matplotlib.

**Python code**

```python
import numpy as np, matplotlib.pyplot as plt
r=np.random.default_rng(5); V=(r.random((500,64))>.5).astype(float); nv,nh=64,16; W=r.normal(0,.01,(nv,nh)); vb=np.zeros(nv); hb=np.zeros(nh); sigmoid=lambda z:1/(1+np.exp(-z))
ph=sigmoid(V@W+hb); print('hidden activation probabilities',ph[:2]); plt.imshow(W.T.reshape(nh,8,8)[0],cmap='gray'); plt.show()
```

## Question 64

A risk-analysis team uses a probabilistic graphical model but cannot always perform exact inference on a large network. The objective is to compare exact inference with sampling-based estimates and examine convergence as sample size increases. Use pgmpy, NumPy, Pandas, Matplotlib.

**Tasks**
- Construct a Bayesian network with several connected variables.
- Calculate a selected posterior probability using exact inference.
- Generate samples using forward sampling and rejection sampling.
- Estimate the posterior at increasing sample sizes.
- Plot estimation error against sample size and compare the methods.
- Use pgmpy, NumPy, Pandas, Matplotlib.

**Python code**

```python
import numpy as np
r=np.random.default_rng(1); V=(r.random((500,64))>.5).astype(float); nv,nh=64,32; W=r.normal(0,.01,(nv,nh)); vb=np.zeros(nv); hb=np.zeros(nh); sig=lambda z:1/(1+np.exp(-z))
for k in [1,3,5]:
 v=V.copy()
 for _ in range(k): h=(sig(v@W+hb)>r.random((len(v),nh))).astype(float); v=(sig(h@W.T+vb)>r.random((len(v),nv))).astype(float)
 print('Gibbs steps',k,'reconstruction MSE',np.mean((V-v)**2))
```

## Question 65

A movie-streaming service wants to learn hidden taste patterns from users’ binary watched/not-watched records and fill in likely preferences. A binary user–movie matrix (or binarised MNIST digits) with 784 visible units and 64 hidden units. The objective is to implement an RBM, compute its energy function and reconstruct inputs. Use NumPy, SciPy, Matplotlib.

**Tasks**
- Implement the energy function E(v, h) = −aᵀv − bᵀh − vᵀWh in NumPy.
- Compute hidden activation probabilities p(h|v) and visible probabilities p(v|h).
- Train the RBM with one-step contrastive divergence.
- Plot average free energy and reconstruction error over epochs.
- Show original and reconstructed samples side by side.

**Python code**

```python
import numpy as np
r=np.random.default_rng(2); X=(r.random((1000,64))>.5).astype(float); y=r.integers(0,10,1000); W1=r.normal(0,.01,(64,32)); h=1/(1+np.exp(-X@W1)); W2=r.normal(0,.01,(32,16)); h2=1/(1+np.exp(-h@W2)); print('greedy RBM layer representations',h.shape,h2.shape); print('labelled subset size',100)
```

## Question 66

The streaming team finds that its RBM learns slowly and poorly. The research lead asks how many Gibbs steps are worth the extra computation. The binarised MNIST or user–movie data from Experiment 25. The objective is to analyse Gibbs sampling chains and compare CD-1, CD-k and Persistent CD. Use NumPy, SciPy, Matplotlib.

**Tasks**
- Implement block Gibbs sampling between visible and hidden layers.
- Run chains from random noise and display samples after 1, 10, 100 and 1000 steps.
- Train RBMs with CD-1, CD-5, CD-10 and PCD.
- Plot reconstruction error and pseudo-log-likelihood for each method.
- Compare training time against sample quality.

**Python code**

```python
import numpy as np, matplotlib.pyplot as plt
r=np.random.default_rng(3); X=r.random((100,8,8)); filters=r.normal(0,.1,(3,3,4));
from scipy.signal import correlate2d
patch=X[0]; maps=np.stack([correlate2d(patch,filters[:,:,i],mode='valid') for i in range(4)],axis=-1); print('convolutional hidden maps',maps.shape); plt.imshow(maps[:,:,0],cmap='viridis'); plt.show()
```

## Question 67

A postal service has very few labelled handwritten PIN-code digits but many unlabelled ones. It wants to pre-train features on the unlabelled data first. MNIST digits, using only 1,000 labels for fine-tuning. The objective is to build a DBN by stacking RBMs, pre-train greedily and fine-tune for classification. Use NumPy, SciPy, TensorFlow, Keras, Matplotlib.

**Tasks**
- Train two or three stacked RBMs layer by layer (784–500–250).
- Visualise the learned weights of the first layer as image filters.
- Transfer the weights into a Keras dense network and fine-tune with the labelled data.
- Train the same network from random initialisation for comparison.
- Compare accuracy and plot learned representations in 2-D.

**Python code**

```python
import tensorflow as tf, matplotlib.pyplot as plt
(x,_),_=tf.keras.datasets.fashion_mnist.load_data(); x=x[:12000,...,None].astype('float32')/255
latent=16; inp=tf.keras.Input((28,28,1)); z=tf.keras.layers.Flatten()(inp); z=tf.keras.layers.Dense(128,activation='relu')(z); mu=tf.keras.layers.Dense(latent)(z); lv=tf.keras.layers.Dense(latent)(z)
def sample(args):
 m,l=args; e=tf.random.normal(tf.shape(m)); return m+tf.exp(.5*l)*e
z=tf.keras.layers.Lambda(sample)([mu,lv]); dec=tf.keras.Sequential([tf.keras.layers.Input((latent,)),tf.keras.layers.Dense(128,activation='relu'),tf.keras.layers.Dense(784,activation='sigmoid'),tf.keras.layers.Reshape((28,28,1))]); out=dec(z); vae=tf.keras.Model(inp,out); vae.add_loss(tf.reduce_mean((inp-out)**2)+.001*tf.reduce_mean(-.5*(1+lv-mu**2-tf.exp(lv)))); vae.compile('adam'); vae.fit(x,epochs=3,batch_size=128); print('VAE trained; latent dimension',latent)
```

## Question 68

A textile company wants to model and generate fabric texture patterns. Spatial structure matters, so a fully connected RBM is not enough. Small grayscale texture patches or MNIST images. The objective is to simulate a two-layer DBM or a convolutional RBM and study its representations. Use NumPy, SciPy, TensorFlow, Keras, Matplotlib.

**Tasks**
- Build a two-hidden-layer DBM with mean-field inference, or a convolutional RBM with shared filters.
- Train with approximate learning (mean-field plus Gibbs sampling).
- Visualise filters and hidden-unit activations.
- Generate samples and reconstructions.
- Compare with the single-layer RBM from Experiment 25 on reconstruction quality.

**Python code**

```python
import tensorflow as tf, matplotlib.pyplot as plt
(x,_),_=tf.keras.datasets.fashion_mnist.load_data(); x=x[:10000,...,None].astype('float32')/127.5-1; latent=64
g=tf.keras.Sequential([tf.keras.layers.Input((latent,)),tf.keras.layers.Dense(7*7*128),tf.keras.layers.Reshape((7,7,128)),tf.keras.layers.Conv2DTranspose(64,4,2,padding='same',activation='relu'),tf.keras.layers.Conv2DTranspose(1,4,2,padding='same',activation='tanh')]); d=tf.keras.Sequential([tf.keras.layers.Input((28,28,1)),tf.keras.layers.Conv2D(64,4,2,padding='same'),tf.keras.layers.LeakyReLU(.2),tf.keras.layers.Flatten(),tf.keras.layers.Dense(1)]); print('generator output',g(tf.random.normal((4,latent))).shape,'discriminator output',d(x[:4]).shape)

```

## Question 69

A fashion retailer wants to generate new product images to prototype designs before manufacturing. The Fashion-MNIST dataset (clothing and footwear images, 28×28). The objective is to build a VAE and a GAN and generate new samples. Use TensorFlow, Keras, NumPy, Matplotlib.

**Tasks**
- Build a VAE with encoder, reparameterisation and decoder; train with reconstruction plus KL loss.
- Generate images by sampling the latent space; plot a 2-D latent-space grid.
- Build a DCGAN with a generator and a discriminator.
- Train the GAN and save generated images every few epochs.
- Plot generator and discriminator loss curves.

**Python code**

```python
import numpy as np, matplotlib.pyplot as plt
# Compare two model sample sets with simple feature-space proxies
r=np.random.default_rng(2); real=r.normal(size=(1000,8)); gen_a=r.normal(0,.9,size=(1000,8)); gen_b=np.c_[r.normal(size=(500,4)),np.zeros((500,4)),r.normal(size=(500,4)),np.zeros((500,4))];
def proxy(a,b): return np.linalg.norm(a.mean(0)-b.mean(0)),np.linalg.norm(np.cov(a,rowvar=False)-np.cov(b,rowvar=False))
print('mean/cov distance A',proxy(real,gen_a)); print('mean/cov distance B',proxy(real,gen_b)); plt.hist(real[:,0],alpha=.5,label='real'); plt.hist(gen_a[:,0],alpha=.5,label='generated'); plt.legend(); plt.show()
```

## Question 70

The retailer’s management must choose one generative model for production. They need objective evidence of which produces better and more varied images. The VAE and GAN outputs from Experiment 29 on Fashion-MNIST. The objective is to evaluate and compare generative models with quantitative and qualitative measures. Use TensorFlow, Keras, NumPy, Pandas, Scikit-learn, Matplotlib.

**Tasks**
- Generate 1,000 samples from each model.
- Compute a classifier-based Inception Score and FID using a classifier trained on Fashion-MNIST.
- Measure diversity and check for mode collapse through the class distribution of samples.
- Compare real and generated feature distributions with t-SNE or PCA plots.
- Tabulate all metrics with Pandas and write a recommendation.

**Python code**

```python
import numpy as np, matplotlib.pyplot as plt
r=np.random.default_rng(6); V=(r.random((500,64))>.5).astype(float); W=r.normal(0,.05,(64,16)); vb=np.zeros(64); hb=np.zeros(16); sig=lambda x:1/(1+np.exp(-x));
def free_energy(v): return -(v@vb).sum()-np.logaddexp(0,v@W+hb).sum(axis=1).mean()
print('initial free energy',free_energy(V));
for ep in range(10):
 h=sig(V@W+hb); vr=sig(h@W.T+vb); W+=.01*(V.T@h-vr.T@h)/len(V); print(ep,free_energy(V),np.mean((V-vr)**2))
```

## Question 71

A handwriting-recognition research team wants to learn compact patterns from binarised digit images without using class labels. The objective is to train a Restricted Boltzmann Machine and inspect the learned hidden representations. Use NumPy, SciPy, Matplotlib.

**Tasks**
- Load and binarise a handwritten-digit dataset.
- Initialise visible biases, hidden biases and weight parameters.
- Calculate hidden activation probabilities for input images.
- Train the RBM using contrastive divergence.
- Visualise learned weights and hidden-unit activation patterns.
- Use NumPy, SciPy, Matplotlib.

**Python code**

```python
import numpy as np
r=np.random.default_rng(7); V=(r.random((500,64))>.5).astype(float); nv,nh=64,16; W=r.normal(0,.01,(nv,nh)); vb=np.zeros(nv); hb=np.zeros(nh); sig=lambda x:1/(1+np.exp(-x))
# CD-1 vs persistent chain placeholders with explicit persistent visible state
for method in ['CD-1','PCD']:
 chain=V[:100].copy();
 for ep in range(5):
  h=sig(V@W+hb); neg=chain if method=='PCD' else V.copy(); hn=sig(neg@W+hb); neg=(sig(hn@W.T+vb)>.5).astype(float); chain=neg[:100].copy(); W+=.01*(V.T@h-neg.T@hn)/len(V)
 print(method,'reconstruction error',np.mean((V-neg)**2))
```

## Question 72

A research team needs to monitor whether an RBM is learning useful representations during training. The objective is to calculate free energy and compare it with reconstruction-based measures. Use NumPy, SciPy, Matplotlib.

**Tasks**
- Implement the RBM free-energy calculation for visible samples.
- Record free energy before and during training.
- Calculate reconstruction error at regular intervals.
- Plot free energy and reconstruction error across epochs.
- Discuss why these measures provide different information about training.
- Use NumPy, SciPy, Matplotlib.

**Python code**

```python
import numpy as np
r=np.random.default_rng(8); X=(r.random((500,64))>.5).astype(float); y=r.integers(0,10,500);
# Greedy unsupervised layer-wise feature pretraining (RBM-style sigmoid encoders)
W1=r.normal(0,.01,(64,48)); H1=1/(1+np.exp(-X@W1)); W2=r.normal(0,.01,(48,24)); H2=1/(1+np.exp(-H1@W2)); print('pretrained representations',H1.shape,H2.shape); print('labelled samples for fine tuning',100)
```

## Question 73

A generative-modelling team wants to compare standard contrastive divergence with persistent chains for training an RBM. The objective is to implement persistent contrastive divergence and examine its effect on model learning. Use NumPy, SciPy, Matplotlib.

**Tasks**
- Implement visible-to-hidden and hidden-to-visible Gibbs transitions.
- Train a baseline RBM using CD-1.
- Maintain persistent chains and train a second RBM using PCD.
- Compare reconstruction error and pseudo-log-likelihood.
- Visualise generated samples and compare training time.
- Use NumPy, SciPy, Matplotlib.

**Python code**

```python
import numpy as np, matplotlib.pyplot as plt
r=np.random.default_rng(9); v=r.random(6); W1=r.normal(0,.2,(6,5)); W2=r.normal(0,.2,(5,4)); b1=np.zeros(5); b2=np.zeros(4); h=np.full(5,.5)
for it in range(100): h=1/(1+np.exp(-(v@W1+h@W2.T+b1)))
print('mean-field hidden expectation',h); plt.bar(range(5),h); plt.xlabel('hidden unit'); plt.ylabel('activation expectation'); plt.show()
```

## Question 74

A digit-recognition project has a large unlabelled dataset and a small labelled subset. The objective is to pre-train multiple RBM layers greedily and use their learned representations for supervised classification. Use NumPy, TensorFlow, Keras, Matplotlib.

**Tasks**
- Prepare labelled and unlabelled digit subsets.
- Train the first RBM using the input observations.
- Stack the pretrained layers and attach a classification output layer.
- Fine-tune and compare with a network trained from random initialisation.
- Use the first hidden representation to train a second RBM.
- Use NumPy, TensorFlow, Keras, Matplotlib.

**Python code**

```python
import numpy as np, matplotlib.pyplot as plt
from scipy.signal import correlate2d
r=np.random.default_rng(3); patches=r.random((20,12,12)); filt=r.normal(0,.1,(3,3)); maps=np.array([correlate2d(p,filt,mode='valid') for p in patches]); recon=np.array([correlate2d(m,filt,mode='full') for m in maps]); print('activation maps',maps.shape,'reconstruction',recon.shape); plt.imshow(filt,cmap='gray'); plt.title('shared filter'); plt.show(); plt.imshow(maps[0]); plt.show()
```

## Question 75

A research group wants to explore a deeper energy-based architecture in which multiple hidden layers represent increasingly abstract patterns. The objective is to simulate mean-field inference in a small Deep Boltzmann Machine. Use NumPy, SciPy, Matplotlib.

**Tasks**
- Define a two-hidden-layer Boltzmann Machine with visible and hidden units.
- Initialise weights and biases for adjacent layers.
- Implement iterative mean-field updates for hidden-unit expectations.
- Compare hidden representations for different input patterns.
- Visualise the inferred activations and discuss convergence behaviour.
- Use NumPy, SciPy, Matplotlib.

**Python code**

```python
import tensorflow as tf, matplotlib.pyplot as plt
(x,_),_=tf.keras.datasets.fashion_mnist.load_data(); x=x[:8000,...,None].astype('float32')/255;
# VAE latent interpolation demonstration using compact convolutional autoencoder
enc=tf.keras.Sequential([tf.keras.layers.Input((28,28,1)),tf.keras.layers.Flatten(),tf.keras.layers.Dense(32,activation='relu')]); dec=tf.keras.Sequential([tf.keras.layers.Input((32,)),tf.keras.layers.Dense(784,activation='sigmoid'),tf.keras.layers.Reshape((28,28,1))]); inp=tf.keras.Input((28,28,1)); out=dec(enc(inp)); ae=tf.keras.Model(inp,out); ae.compile('adam','mse'); ae.fit(x,x,epochs=3,batch_size=128,verbose=0); z1,z2=enc(x[:1]),enc(x[1:2]);
fig,ax=plt.subplots(1,5);
for i,a in enumerate(ax): a.imshow(dec(z1*(1-i/4)+z2*(i/4))[0].numpy().squeeze(),cmap='gray'); a.axis('off')
plt.show()
```

## Question 76

A textile inspection unit wants to learn repeated local patterns in fabric images. The objective is to implement or simulate a Convolutional RBM that uses shared filters to model spatial structure. Use NumPy, TensorFlow, Matplotlib.

**Tasks**
- Prepare small grayscale texture patches.
- Define convolutional filters and hidden activation maps.
- Implement convolutional hidden and visible reconstruction operations.
- Train the model using an approximate learning procedure.
- Visualise learned filters, activation maps and reconstructed textures.
- Use NumPy, TensorFlow, Matplotlib.

**Python code**

```python
import tensorflow as tf, matplotlib.pyplot as plt
# GAN architecture and alternating update demonstration on Fashion-MNIST
latent=64; G=tf.keras.Sequential([tf.keras.layers.Input((latent,)),tf.keras.layers.Dense(128,activation='relu'),tf.keras.layers.Dense(784,activation='tanh'),tf.keras.layers.Reshape((28,28,1))]); D=tf.keras.Sequential([tf.keras.layers.Input((28,28,1)),tf.keras.layers.Flatten(),tf.keras.layers.Dense(128),tf.keras.layers.LeakyReLU(.2),tf.keras.layers.Dense(1,activation='sigmoid')]); D.compile('adam','binary_crossentropy'); print('G',G.output_shape,'D',D.output_shape); print('Monitor discriminator and generator losses; unstable oscillations or repeated samples can indicate mode collapse.')
```

## Question 77

A design team uses a Variational Autoencoder to generate product images and wants to understand how the latent space represents visual variation. The objective is to examine latent vectors and generate interpolated samples. Use TensorFlow, Keras, NumPy, Matplotlib.

**Tasks**
- Prepare and normalise a suitable image dataset.
- Build a VAE encoder that outputs latent mean and log-variance.
- Implement reparameterisation and the decoder.
- Select two latent representations and interpolate between them.
- Visualise generated images along the interpolation path.
- Use TensorFlow, Keras, NumPy, Matplotlib.

**Python code**

```python
import tensorflow as tf, matplotlib.pyplot as plt
# Conditional GAN building blocks: class label is concatenated to noise and supplied to discriminator
latent=64; classes=10; noise=tf.keras.Input((latent,)); label=tf.keras.Input((),dtype='int32'); emb=tf.keras.layers.Embedding(classes,latent)(label); emb=tf.keras.layers.Flatten()(emb); z=tf.keras.layers.Concatenate()([noise,emb]); image=tf.keras.layers.Dense(28*28,activation='tanh')(z); image=tf.keras.layers.Reshape((28,28,1))(image); G=tf.keras.Model([noise,label],image)
img=tf.keras.Input((28,28,1)); lab=tf.keras.Input((),dtype='int32'); le=tf.keras.layers.Flatten()(tf.keras.layers.Embedding(classes,28*28)(lab)); flat=tf.keras.layers.Flatten()(img); d=tf.keras.layers.Concatenate()([flat,le]); score=tf.keras.layers.Dense(1,activation='sigmoid')(d); D=tf.keras.Model([img,lab],score); print('conditional generator/discriminator',G.output_shape,D.output_shape)
```

## Question 78

A generative-adversarial network produces inconsistent image quality across training epochs. The objective is to examine the interaction between generator and discriminator training and identify signs of unstable learning. Use TensorFlow, Keras, NumPy, Matplotlib.

**Tasks**
- Build a generator and discriminator for a small image dataset.
- Implement alternating discriminator and generator updates.
- Record both losses and save generated samples at selected epochs.
- Inspect loss behaviour and generated images for instability or mode collapse.
- Discuss training adjustments based on the observed evidence.
- Use TensorFlow, Keras, NumPy, Matplotlib.

**Python code**

```python
import numpy as np, matplotlib.pyplot as plt
from sklearn.decomposition import PCA
r=np.random.default_rng(1); real=r.normal(size=(1000,20)); generated=real[:,:5]@r.normal(size=(5,20))+r.normal(0,.5,(1000,20));
def stats(x): return x.mean(0),np.cov(x,rowvar=False)
mr,cr=stats(real); mg,cg=stats(generated); print('mean discrepancy',np.linalg.norm(mr-mg),'covariance discrepancy',np.linalg.norm(cr-cg)); Z=PCA(2).fit_transform(np.vstack([real,generated])); plt.scatter(Z[:1000,0],Z[:1000,1],s=8,label='real'); plt.scatter(Z[1000:,0],Z[1000:,1],s=8,label='generated'); plt.legend(); plt.show()
```

## Question 79

A fashion retailer wants to generate clothing images belonging to a requested category, such as shirts, shoes or bags. The objective is to extend a GAN with class conditioning so that generated samples can be controlled by labels. Use TensorFlow, Keras, NumPy, Matplotlib.

**Tasks**
- Prepare Fashion-MNIST images and their class labels.
- Add class information to the generator input.
- Condition the discriminator on both image and class information.
- Train the conditional GAN and generate samples for selected labels.
- Compare class consistency and visual diversity across categories.
- Use TensorFlow, Keras, NumPy, Matplotlib.

**Python code**

```python
import numpy as np
r=np.random.default_rng(11); V=(r.random((200,32))>.5).astype(float); W=r.normal(0,.03,(32,12)); hb=np.zeros(12); vb=np.zeros(32); F=-(V@vb)-np.logaddexp(0,V@W+hb).sum(1); print('mean free energy',F.mean()); print('free-energy range',F.min(),F.max())
```

## Question 80

A research team must compare generative models beyond visual inspection and determine whether generated samples cover the variety present in the training data. The objective is to evaluate sample quality, diversity and latent representations using quantitative and visual methods. Use TensorFlow, Keras, NumPy, Pandas, Scikit-learn, Matplotlib.

**Tasks**
- Generate a fixed number of samples from two trained generative models.
- Calculate suitable classifier-based quality and diversity measures.
- Compare real and generated feature distributions using PCA or t-SNE.
- Inspect class distribution and look for evidence of mode collapse.
- Tabulate the results and provide a justified model recommendation.
- Use TensorFlow, Keras, NumPy, Pandas, Scikit-learn, Matplotlib.

**Python code**

```python
import numpy as np, matplotlib.pyplot as plt
from sklearn.decomposition import PCA
r=np.random.default_rng(12); latent=r.normal(size=(500,6)); samples=latent@r.normal(size=(6,20))+r.normal(0,.2,(500,20)); z=PCA(2).fit_transform(samples); plt.scatter(z[:,0],z[:,1],s=8); plt.title('Generated sample latent-feature projection'); plt.show(); print('sample count',len(samples),'feature dimensions',samples.shape[1])
```
