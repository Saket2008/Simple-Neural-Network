import random
import math

inp=[] #Input (Activations of input layer nodes)
#List of weight
w=[-2.289412772558219, 5.113235992373471, -4.590647445549074, -6.584003825279135, -3.7585306805831364, 0.5150010264969107, 1.1107773457813435, -11.78695501432066, -0.3613057214736869, -0.5416448319043103, 0.9537007084842636, 12.974419939673039, 11.722375060519946, -0.08431457183719829, -0.06957961783206414, 0.4690437061791833, 6.217053818055652, 5.221084965638645, -6.597278395166143, -4.636189484697025, -3.9963602389377115, 5.85317136548036, 3.638995723119635, 4.902604676282316, -5.503398583018342, 7.9182404102203225, 1.7670270478645527, -5.74467427982628, -3.9450433304402233, -4.83485145780606, 2.0886365643402187, 1.5814508748896343, -6.254951342252479, 9.002128904312594, -4.808745179056909, -2.2135784188078453, -2.5273747708768557, 7.815121799874154, -7.956867035555339, 3.988001306944, -7.514525752754852, -1.832512111349404, 5.566794776819515, 4.057879551630569, 4.225128592485873, 3.7312353791909803, -5.283149257027272, -3.5446078923672233, -4.5767927649604685, 6.627487017059841, -1.0864916494302452, -5.647066967036668, -4.924163751005872, 7.295068393896704, 5.806567788088606]
#List of bias
b=[1.2213439438236504, 4.587787114820645, 5.275847840289146, -6.583810914593607, -5.760862085823148, 0.865436982530814, -1.0862935953674813, 1.8728232182447322, -0.30506138681710127, 1.5148971382263703, -0.9810883736932863, 1.090269887300597, -0.5167838704246328]
Desired=[]
Cost=[]
H=[]
O=[]
nI=3 #Nodes in input layer
nH=5 #Nodes in hidden layer
nO=8 #Nodes in output layer
alpha=0.3 #Learning rate
batchSize = 20 #Batch size of training data
episodes=0 #Number of learning iterations
weightChange=[]
biasChange=[]
tests=1000

#Randomise initial weights and biases
def randomiseParameters():
    for i in range(nI*nH+nH*nO):
        r=random.uniform(-1,1)
        w.append(round(r,4))

    for i in range(nH+nO):
        r=random.uniform(-1,1)
        b.append(round(r,4))

#Activation function: Sigmoid
def sigmoid(i):
    S=1/(1+math.exp(-1*i))
    return S

#Activation function: Softmax
def softmax(z):
    m = max(z)  # numerical stability
    exps = [math.exp(i - m) for i in z]
    s = sum(exps)
    return [e / s for e in exps]

#Calculating the activation of each node
def act(L,j):
    a=0
    z=0
    if L == 2 and j>=0 and j<=(nH-1):
        for i in range(nI):
            W=w[nI*j+i]
            z+=inp[i]*W
        z+=b[j]
        a=sigmoid(z)
        return a
    if L == 3 and j>=0 and j<=(nO-1):
        for i in range(nH):
            W=w[nI*nH+nH*j+i]
            z+=H[i]*W
        z+=b[nH+j]
        a=z
        return a

#Desired output
def desire():
    s=0
    for i in range(len(inp)):
        if inp[i]>=0.5:
            s+=2**(nI-1-i)
    return s

#Randomise the input data
def randomiseInp():
    global Desired
    global inp
    inp=[random.uniform(0,1),random.uniform(0,1),random.uniform(0,1)]
    Desired=[0,0,0,0,0,0,0,0]
    Desired[desire()]=1

#Saving the activations of hidden layer in a list
def hiddenAct():
    global H
    H=[]
    for i in range(nH):
        H.append(act(2,i))

#Saving the output for each training data in list
def run():
    global O
    hiddenAct()
    O=[]
    temp=[]
    for i in range(nO):
        temp.append(act(3,i))
    O=softmax(temp)

#Calculating the cost for each training data
def calcCost():
    cost=0
    eps=10**(-9) #To prevent infinities
    for i in range(len(O)):
         cost+=-Desired[i]*math.log(O[i]+eps)
    return cost

#Calculating the average cost of a batch of training data
def calcAvgCost():
    s=0
    for i in Cost:
        s+=i
    s=s/len(Cost)
    return s

#Calculating change in cost wrt change in weight
def deltaWeight(i):
    if i <= (nI*nH-1):
        c=0
        for j in range(nO):
            c+=(O[j]-Desired[j])*w[nI*nH+j*nH+i//nI]*H[i//nI]*(1-H[i//nI])*inp[i%nI]
        return c 
    if i >=(nI*nH):
        c=(O[(i-(nI*nH))//nH]-Desired[(i-(nI*nH))//nH])*H[(i-(nI*nH))%nH]
        return c

#Gradient of cost wrt weight
def changeWeights():
    L=[]
    for i in range(len(w)):
        L.append(deltaWeight(i))
    return L

#Calculating change in cost wrt change in weight
def deltaBias(i):
    if i <= (nH-1):
        c=0
        for j in range(nO):
            c+=(O[j]-Desired[j])*w[nI*nH+j*nH+i]*H[i]*(1-H[i])
        return c 
    if i >=nH:
        c=O[i-nH]-Desired[i-nH]
        return c

#Gradient of cost wrt bias
def changeBiases():
    L=[]
    for i in range(len(b)):
        L.append(deltaBias(i))
    return L

#Updating weights and bias to reduce cost
def learn():
    global weightChange
    global biasChange
    global Cost
    for i in range(len(w)):
        w[i]=w[i]-alpha*weightChange[i]/batchSize
    for i in range(len(b)):
        b[i]=b[i]-alpha*biasChange[i]/batchSize

    #Resetting list for next batch
    weightChange=[]
    biasChange=[]
    Cost=[]

#Saving the parameters of this AI for future use
def saveParameters():
    f=open("Parameters of AI.txt","a+")
    f.write("\nweights: "+str(w)+"\n")
    f.write("bias: "+str(b)+"\n")
    f.close()

#Running the AI
#randomiseParameters()
for t in range(episodes):
    for i in range(batchSize):
        randomiseInp()
        run()
        Cost.append(calcCost())
        if weightChange==[]:
            weightChange=changeWeights()
            biasChange=changeBiases()
        else:
            for s in range(len(w)):
                weightChange[s]+=changeWeights()[s]
            for s in range(len(b)):
                biasChange[s]+=changeBiases()[s]

    print()
    print(f"Average Cost for batch {t+1}:",calcAvgCost())
    learn()

#Testing AI
correct=0
for l in range(tests):
    print()
    randomiseInp()
    run()
    print("Input:",inp)
    for i in range(len(O)):
        print(f"{i}:", O[i])
    print("Desired output:",desire())
    print("Got output: ", O.index(max(O)))
    print("Cost: ",calcCost())
    if desire()==O.index(max(O)):
        correct+=1
if tests!=0:
    Accuracy=correct*100/tests
    print("Accuracy:",Accuracy,"%")
#saveParameters()