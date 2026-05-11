import scipy.io
import numpy as np
from plotting_graphs import plot_data, plot_graph_fancy, MWDST, plot_MWDST
from itertools import combinations

def det_of_cov(M, eps=1e-10):
    cov = np.cov(M, rowvar=False)
    return np.linalg.det(cov + eps * np.eye(cov.shape[0]))

def compute_CDI(indx, indy, indz, data):  # I(x → y || z)
    cdi = 0
    days, ts, n = data.shape

    for day in range(1, days):
        xt_1  = data[day - 1, :, indx]  # x(t−1)
        yt    = data[day, :, indy] # y(t)
        yt_1  = data[day - 1, :, indy] # y(t−1)
        zt_1  = data[day - 1, :, :][:, indz] # z(t−1)

        V1 = np.column_stack([yt, yt_1, zt_1])
        V2 = np.column_stack([xt_1, yt_1, zt_1])
        V3 = np.column_stack([yt_1, zt_1])
        V4 = np.column_stack([xt_1, yt, yt_1, zt_1])

        s1 = det_of_cov(V1)
        s2 = det_of_cov(V2)
        s3 = det_of_cov(V3)
        s4 = det_of_cov(V4)

        cdi += np.log((s1 * s2) / (s3 * s4))

    return 0.5 * cdi

def compute_DI(indx, indy, data):  # I(x → y)
    di = 0
    days, ts, n = data.shape

    for day in range(1, days):
        xt_1 = data[day - 1, :, :][:, indx]
        #xt_1  = data[day - 1, :, indx]  # x(t−1)
        yt    = data[day, :, indy] # y(t)
        yt_1  = data[day - 1, :, indy] # y(t−1)

        V1 = np.column_stack([yt, yt_1])
        V2 = np.column_stack([xt_1, yt_1])
        V3 = yt_1
        V4 = np.column_stack([xt_1, yt, yt_1])

        s1 = det_of_cov(V1)
        s2 = det_of_cov(V2)
        s3 = np.cov(V3)
        s4 = det_of_cov(V4)

        di += np.log((s1 * s2) / (s3 * s4))

    return 0.5 * di

def DI_matrix(data):
    days, ts, n = data.shape
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i==j: continue
            dij = compute_DI(i, j, data) #dij: di from i to j
            D[i, j] = dij
    return(D)


#--------------- Structure learning ALG------------------------
def EdgeTest(data, eps):
    days, ts, n = data.shape
    A = np.zeros((n,n))
    for i in range(n):
        for j in range(n):
            if i == j: continue
            indz = [k for k in range(n) if k not in (i, j)] # indexes not (i,j)
            cdij = compute_CDI(i, j, indz, data)  # cdi from i to j given z
            if cdij>eps:
                A[i,j] = 1 # i is a parent of j
    return(A)

def ParentSetSearch(data, eps):
    days, ts, n = data.shape
    A = np.zeros((n, n))

    for j in range(n):
        Aj = [k for k in range(n) if k != j]

        for i in Aj.copy():
            cond_set = [k for k in Aj if k != i]
            cdij = compute_CDI(i, j, cond_set, data)
            if cdij > eps:
                A[i, j] = 1
            else:
                Aj.remove(i)
    return A


def BoundedInK(data, K, THRESHOLD):
    days, ts, n = data.shape
    A = np.zeros((n, n))

    for j in range(n):
        indexes = [k for k in range(n) if k != j]
        B = list(combinations(indexes, K))
        scoresB = []

        for b in B:
            b = list(b)
            scoresB.append(compute_DI(b, j, data))

        scoresB = np.array(scoresB)
        max_score = np.max(scoresB)
        best_indices = np.where(abs(scoresB- max_score)<THRESHOLD)[0]
        best_sets = [set(B[i]) for i in best_indices]
        final_parents = set.intersection(*best_sets) if best_sets else set()
        #top_k = 3
        #top_indices = np.argsort(scoresB)[-top_k:]
        #best_sets = [set(B[i]) for i in top_indices]
        #final_parents = set.intersection(*best_sets) if best_sets else set()

        for i in final_parents:
            A[i, j] = 1

    return A

#--------------- Graph Approximation ALG------------------------
def BestParentApproximation(DI):
    n,_ = DI.shape
    A = np.zeros((n, n))

    for j in range(n):
        ind_max = np.argmax(DI[:, j])
        A[ind_max,j] = 1
    return(A)

#--------------- CAUSAL GRAPH ALG------------------------
def EmpiricalCrossCov(X,Y):
    X_centered = X - X.mean(axis=0)
    Y_centered = Y - Y.mean(axis=0)
    return X_centered.T @ Y_centered / (X.shape[0] - 1)

def ComputeVARMatrix(data):
    days, ts, n = data.shape

    sigma0 = np.zeros((n,n))
    sigma1 = np.zeros((n, n))

    for t in range(1,days):
        xt = data[t,:,:]
        xt_1 = data[t-1,:,:]

        sigma0 += EmpiricalCrossCov(xt, xt)
        sigma1 += EmpiricalCrossCov(xt, xt_1)

    sigma0/=(days-1)
    sigma1/=(days-1)

    return sigma1 @ np.linalg.inv(sigma0)

def ComputeAdjacencyMatrix(M,eps):
    n,_ = M.shape
    A = np.zeros((n,n))

    for i in range(n):
        for j in range(n):
            if abs(M[i,j]) > eps and i!=j:
                A[i,j] = 1

    return A


# DATA
dataset = scipy.io.loadmat("/Users/magda/Desktop/causal_inference/Data_new.mat")
data = dataset['DI']
eps = 0.6

# plot the time series
# plot_data(data,0)

# -------------LEARN THE DIG USING CDI----------------
#EdgeTest Alg
EdgeTestMatrix = EdgeTest(data, eps)
tit = f"DIG using the EdgeTest with eps={eps}"
plot_graph_fancy(EdgeTestMatrix,tit)

# ParentSetSearch ALG
ParentSetSearchMatrix = ParentSetSearch(data,eps)
tit = f"DIG using the ParentSetSearch with eps={eps}"
plot_graph_fancy(ParentSetSearchMatrix,tit)

# BoundedInK ALG
K = 5
BoundedInK_Matrix = BoundedInK(data, K, 0.05)
tit = f"DIG with maximum K={K} parents"
plot_graph_fancy(BoundedInK_Matrix,tit)


# -------------------- GRAPH APPROXIMATION---------------------
DI = DI_matrix(data)

BestParentApproximation_Matrix = BestParentApproximation(DI)
tit = f"DIG using the BestParentApproximation"
plot_graph_fancy(BestParentApproximation_Matrix, tit)

#Best tree approximation
plot_MWDST(MWDST(DI), f"Best tree approximation using MWDST")

# -------------------- CAUSAL GRAPH ---------------------
eps = 1.3
VAR_Matrix = ComputeVARMatrix(data)
A = ComputeAdjacencyMatrix(VAR_Matrix,eps)
plot_graph_fancy(A, f"Causal Graph for VAR(1) Model with eps={eps}")

