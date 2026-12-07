#almacenaremos aquí los métodos elegidos para poder importarlos limpiamente a optimal methods sin sobrecargar la pestaña.
import numpy as np
#1_sistemas de ecuaciones: distribución de masas:
def LU_factor(A,b):
    N=len(b)
    L,U=np.zeros((N,N)),np.zeros((N,N))
    P=np.eye(N)

    U[:,:]=A[:,:].astype(float)
    print(U)
    for i in range(N):
        max_row=i+np.argmax(np.abs(U[i:,i]))
        if U[max_row,i]==0:
            raise ValueError("singular")
        if max_row !=i:
            U[[i, max_row]]=U[[max_row, i]]
            P[[i, max_row]]=P[[max_row, i]]
            L[[i, max_row],:i]=L[[max_row,i],:i]
        L[i,i]=1
        for j in range(i+1, N):
            factor = U[j,i]/U[i,i]
            L[j,i]=factor
            U[j,i:]=U[j,i:]-factor*U[i,i:]
    Pb = np.matmul(P, b) #cambiamos el orden de filas y aplicamos los cambios de pivoteo a b
    y = np.zeros(N) #resolvemos la parte Ly=b
    for i in range(N):
        y[i] = Pb[i] - np.dot(L[i, :i], y[:i])
    x = np.zeros(N) #resolvemos la parte Ux=y
    for i in range(N - 1, -1, -1):
        x[i] = (y[i] - np.dot(U[i, i+1:], x[i+1:])) / U[i, i]

    return x


#2_Regresión lineal: calibración de sensor:

#3_Integración numérica 1D: Altitud:

#4_Interpolación 1D: Densidad atmosférica:

#5_Derivación 1D: Aceleración:
def Lagrange_polynomials( x, xp ):  #con x siendo los nodos de t elegidos, y xp 
    N = len(x)
    Lagrange = np.zeros((N,N,N)) #derivada, polinomio j, orden
    for  j in range(N):  #cada polinomio j
        Lagrange[0, j, 0] = 1 #orden 0 es igual a 1   
        n = 1 
        for i in range(N): 
            if i!=j:   #todo i diferente de j
                for k in range(N-1, -1, -1): # orden k
                    Lagrange[k,j,n] = ( Lagrange[k,j,n-1] *( xp - x[i] ) + k * Lagrange[k-1,j,n-1] )/( x[j] - x[i] ) 
                n = n + 1 
    return Lagrange[:,:,N-1] 

def FD_formulas(x): 
    N = len(x)
    # derivada, polinomio j, valor i(punto)
    D = np.zeros((N,N,N)) 
    for i in range(len(x)):
        D[:,:,i] = Lagrange_polynomials(x, x[i])

    return D 


#6_Ecuación no lineal: puntos críticos:
def my_biseccion(g:callable,a:float,b:float)->float:
    x1,x2=a,b
    tolerance= 10e-15
    n_iter=0
    while abs(x1-x2)>=tolerance or n_iter<100:
        xm=(x1+x2)/2
        if g(xm)*g(x2)>=0:
            x2=xm
            n_iter=n_iter+1
        else:
            x1=xm
            n_iter=n_iter+1
    return xm