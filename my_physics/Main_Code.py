#Una vez realizados los códigos de los diferentes métodos aplicables a cada problema físico planteado, es hora de decicir cual es 
#el método óptimo para cada apartado y hallar los resultados específicos.
import numpy as np
print("resultados del análisis telemétrico de la aeronave de lanzamiento Ares-I")



#---------------------------------------------------------------------------------------------------------------------------
print("->Apartado 1: Distribución de masas")#1_Sistemas de ecuaciones: distribución de masas:
#---------------------------------------------------------------------------------------------------------------------------

#Datos: Dado una relación que deben cumplir los tanques de combustible.
#sistema y relaciones a cumplir:
B=np.array([[1, 1, 1],
         [1, 1, -1],
         [1, -2, 0]])
v=np.array([50000, 15000, 0])
#método: elegimos la factorización LU, pues no podemos aplicar métodos iterativos al sistema, al tener 0 en la diagonal y un 
#radio espectral >1, además, frente a Gauss, de la factorización LU obtenemos una las triangulares de la matriz B, así como una resolución
#y código más conciso que con Gauss.
def MyLU_factor(A,b):
    N=len(b)
    L,U=np.zeros((N,N)),np.zeros((N,N))
    P=np.eye(N)

    U[:,:]=A[:,:].astype(float)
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
#resultados:
print("Las masas correspondientes a los 3 tanques de combustible m1, m2 y m3 son de", MyLU_factor(B,v),"Kg")



#---------------------------------------------------------------------------------------------------------------------------
print("->Apartado 5: Aceleración estructural de la aeronave")#5_Derivación 1D: Aceleración:
#---------------------------------------------------------------------------------------------------------------------------

#datos: Dada la velocidad de la aeronave en función del tiempo, calcularemos la derivada, es decir la aceleración en función del
#tiempo, y calcularemos la aceleración en distintos puntos
def v_vuelo(t_vuelo): 
    return 2500*(1 / (1 + np.exp(-0.05 * (t_vuelo- 60))))-118
#debemos calcular el perfil aceleración de la aeronave a través de derivación de la función v_vuelo:
#valores de t:
t0=np.array([20,25,30,35,40])
#función derivada según su definición.
def derivate(q,x):
    h=1e-5
    return(q(x+h)-q(x-h))/(2*h)
v0=np.array([v_vuelo(t0)])


#función de derivación según Lagrange: Obetenemos las matrices que nos permiten el cálculo de la primera y segunda derivada de los
#datos que proporcionamos a la función.
def My_Lagrange( x, xp ):  #con x siendo los nodos de t elegidos, y xp 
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

def MY_FD_formulas(x): 
    N = len(x)
    # derivada, polinomio j, valor i(punto)
    D = np.zeros((N,N,N)) 
    for i in range(len(x)):
        D[:,:,i] = My_Lagrange(x, x[i])

    return D 

#Resultados
D1=MY_FD_formulas(t0) #matrices del cálculo de los polinomios para orden 0,1 y 2, como nos interesa la primera derivada:
print("La aceleración que toma la aeronave en los t elegidos es de:", np.matmul(v0,D1[1,:,:]),"m/s^2 respectivamente") #valores de aceleración en los puntos de t elegidos.



#---------------------------------------------------------------------------------------------------------------------------
print("->Apartado 6: Instantes críticos de vuelo")#6_Ecuación no lineal: puntos críticos: 
#---------------------------------------------------------------------------------------------------------------------------

#añadimos también la función f(t), de la cual deberemos obtener los puntos de t en que la aeronave alcanza velocidad de 340 m/s,
#adaptándolo a la función, aquellos puntos donde f(t) es 0.
#datos:
def f(t:float)->float:
    return (2500*(1/(1+np.exp(-0.05*(t-60))))-118)-340
#necesitamos también la ya puesta derivada.

#función: aplicaremos la bisección, pues será más fácil obtener la aproximación en un rango de valores similar a [0,60] frente a 
#la necesidad de una semilla aproximada en newton raphson, además, siendo más rápida en la iteración que la secante.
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

#resultados:
print("el instante en que la aeronave rompe la barrera del sonido, alcanzando la velocidad de 340 m/s es el t=", my_biseccion(f,0,60),"segundos")



#---------------------------------------------------------------------------------------------------------------------------
#Código de interfaz:
#---------------------------------------------------------------------------------------------------------------------------

import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button

amp= 1.0
freq= 1.0
fig,ax=plt.subplots()
plt.subplots_adjust(bottom=0.25)
t=np.linspace(0.0,2 * np.pi,1000)
s=amp*np.sin(freq*t)
l,=ax.plot(t,s,lw=2)
ax_slider=plt.axes([0.25,0.1,0.65,0.03],facecolor='lightgoldenrodyellow')
slider= Slider(ax_slider, 'frequency', 0.1, 5.0, valinit=freq)

def update(val):
    freq=slider.val
    l.set_ydata()
    fig.canvas.draw.idle()

slider.on_changed(update)
plt.show

#1_masas: gráfica de barras (sin slider)
# Datos
Tanques = ['m1', 'm2', 'm3']
Masas = MyLU_factor(B,v)

# Crear gráfico
fig, ax = plt.subplots()
ax.bar(Tanques, Masas)

# Etiquetas y título
plt.xlabel('Tanques')
plt.ylabel('Masa(kg)')
plt.title('Balance de masas de propelente')

# Mostrar
plt.show()
#5_aceleración: gráfica de pendiente
#6_punto crítico: gráfica de barra que resalta cuando se hace 0