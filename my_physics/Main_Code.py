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
#radio espectral >1, además, frente a Gauss, de la factorización LU obtenemos una las triangulares de la matriz B,
#y la capacidad de reutilizar la factorización incluso si se varían los términos independientes.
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






#--------------------------------------------------------------------------------------------------------------------------
print("->Apartado 2: Presión dinámica de la aeronave")#2_Regresión lineal: presión dinámica:
#--------------------------------------------------------------------------------------------------------------------------
#datos: Dado un conjunto de datos de voltaje y presión, se desea obtener la relación lineal entre ambos, es decir, la ecuación de la recta que mejor se ajusta a los datos.
def regresion_lineal(V, P):
    # Matriz con voltaje y una columna de unos
    X = np.column_stack((V, np.ones_like(V)))
    theta1, theta0 = np.linalg.lstsq(X, P, rcond=None)[0]
    return theta1, theta0 
    # Devuelve ambos coeficientes

V_sensor = np.array([0.5, 1.2, 2.3, 3.1, 4.0, 4.8])
P_sensor = np.array([10.1, 25.5, 48.0, 65.2, 83.9, 101.3])

X = np.column_stack((V_sensor, np.ones_like(V_sensor)))
theta1, theta0 = regresion_lineal(V_sensor, P_sensor)

print(f"La relación lineal que ajusta la presión dinámica en función del voltaje es P(V) = {theta1:.3f}V + {theta0:.3f} kPa")







#-------------------------------------------------------------------------------------------------------------------------
print("->Apartado 3: Altitud de la aeronave")#3_Integración 1D: Altitud:
#--------------------------------------------------------------------------------------------------------------------------
#datos: Dada la velocidad de la aeronave en función del tiempo, calcularemos la altitud en función del tiempo, es decir, integraremos la función v(t) para obtener h(t).
#metodo elegido es la regla de Simpson, pues es un método de integración numérica que nos permite obtener una aproximación de la integral de una función a partir de un conjunto de puntos, 
#Más preciso que otros métodos como el trapecio o el punto medio.
def my_altitud_simpson(t, v, h0=0):
    t = np.asarray(t, dtype=float)
    v = np.asarray(v, dtype=float)

    dt = np.diff(t)
    if len(t) < 3 or (len(t) - 1) % 2 != 0 or len(t) != len(v):
        raise ValueError("t y v deben ser arrays unidimensionales de la misma longitud.")
    if not np.allclose(dt, dt[0]):
        raise ValueError("La regla de Simpson de este código requiere tiempos uniformes.")

    h_vuelo = np.empty_like(v)

    # Altitudes en índices pares
    h_vuelo[::2] = h0 + np.r_[0, np.cumsum((dt[0] / 3) * (v[:-2:2] + 4 * v[1:-1:2] + v[2::2]))]

    # Altitudes en índices impares
    h_vuelo[1::2] = h_vuelo[:-1:2] + (dt[0] / 12) * (5 * v[:-2:2] + 8 * v[1:-1:2] - v[2::2])

    return h_vuelo


t_vuelo = np.linspace(0, 120, 121)
v_vuelo = 2500 / (1 + np.exp(-0.05 * (t_vuelo - 60))) - 118

h_vuelo = my_altitud_simpson(t_vuelo, v_vuelo)
print("La altitud final alcanzada por la aeronave tras los 120 segundos de vuelo es de", h_vuelo[-1], "m")





#---------------------------------------------------------------------------------------------------------------------------
print("->Apartado 4: Densidad atmosférica de la aeronave")#4_Interpolación 1D: Densidad Atomosférica:
#---------------------------------------------------------------------------------------------------------------------------
#datos: Dada la densidad atmosférica en función de la altitud, calcularemos la densidad en función de la altitud, es decir, interpolaremos la función  para obtenerla en distintos puntos.
def my_interpolacion_1D(x, x_tab, y_tab):
    indices = np.searchsorted(x_tab, x, side="right") - 1
    indices = np.clip(indices, 0, len(x_tab) - 2)
    x = np.clip(x, x_tab[0], x_tab[-1])

    return y_tab[indices] + (x - x_tab[indices]) * ((y_tab[indices + 1] - y_tab[indices])/ (x_tab[indices + 1] - x_tab[indices]))


altitudes_tab = np.array([0, 5000, 10000, 15000, 20000, 25000, 30000])
densidades_tab = np.array([1.225, 0.736, 0.413, 0.194, 0.088, 0.040, 0.018])

t_vuelo = np.linspace(0, 120, 121)
v_vuelo = 2500 / (1 + np.exp(-0.05 * (t_vuelo - 60))) - 118
#usamos como valores de altitud los calculados en el apartado anteerior.
densidad_vuelo = my_interpolacion_1D(h_vuelo, altitudes_tab, densidades_tab)

print("La evolución de la densidad atmosférica en función del tiempo (en una muestra de cada 20s) de vuelo es:")
print("Tiempo [s] | Densidad [kg/m³]")
print(np.column_stack((t_vuelo[::20], densidad_vuelo[::20])))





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
v0=v_vuelo(t0)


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
v_target=340
def f(t:float)->float:
    return (2500*(1/(1+np.exp(-0.05*(t-60))))-118)-v_target
#necesitamos también la ya puesta derivada.

#función: aplicaremos la bisección, pues será más fácil obtener la aproximación en un rango de valores similar a [0,60] frente a 
#la necesidad de una semilla aproximada en newton raphson, además, asegura la convergencia de la función si hay cambios de signo en el intervalo.
def my_biseccion(g:callable,a:float,b:float)->float:
    x1,x2=a,b
    tolerance= 10e-15
    n_iter=0
    while abs(x1-x2)>=tolerance and n_iter<100:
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


#1_masas: gráfica de barras 
Tanques = ['m1', 'm2', 'm3']
Masas = MyLU_factor(B,v)
colores=['steelblue','darkorange','seagreen']
elementos_ap1={'texto':None}
def masas():
    ax_slider.set_visible(False)
    ax.bar(Tanques, Masas, color=colores, edgecolor='black')
    ax.set_xlabel('Tanque',fontweight='bold')
    ax.set_ylabel('Masa (kg)',fontweight='bold')
    ax.set_title('Balance de masas de propelente',fontweight='bold')
    elementos_ap1['texto'] = ax.text(0.33, 0.94, f'$masa_{{1}}$ = {MyLU_factor(B,v)[0]:.0f} kg\n$masa_{{2}}$ = {MyLU_factor(B,v)[1]:.0f} kg\n$masa_{{3}}$ = {MyLU_factor(B,v)[2]:.0f} kg',transform=ax.transAxes,fontsize=13,verticalalignment='top',bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    ax.grid(True, alpha=0.3)
    fig.canvas.draw_idle()

#2_Sensor de presión: dispersión de los puntos e interpolación
V_linea = np.linspace(0, 5.2, 100)
P_linea = theta1 * V_linea + theta0
def Presion_dinamica():
    ax_slider.set_visible(False)
    ax.scatter(V_sensor, P_sensor, color='navy', label='Datos del sensor', zorder=3)
    ax.plot(V_linea, P_linea, color='crimson', linewidth=2, 
         label=f'Ajuste lineal: P(V) = {theta1:.2f}V + {theta0:.2f}')
    ax.set_ylabel('Presión dinámica [kPa]',fontweight='bold')
    ax.set_xlabel('Voltaje [V]', fontweight= 'bold')
    ax.set_title('Calibración del sensor de presión dinámica',fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend()
    fig.canvas.draw_idle()

#3_Altitud: gráfica de recta.
#usaremos de datos los obtenidos en el apartado correspondiente, en concreto, las velocidades, tiempos y alturas de vuelo.
def altitud():
    ax.plot(t_vuelo, h_vuelo, color='seagreen', linewidth=2.2, label='Altitud $h(t)$ (Simpson)') 
    ax_slider.set_visible(False)
    ax.scatter(t_vuelo[-1], h_vuelo[-1], color='navy', zorder=4) #resaltamos el punto de máxima altitud a 120s.
    ax.annotate(f'Altitud final: {h_vuelo[-1]:.1f} m',
             xy=(t_vuelo[-1], h_vuelo[-1]),
             xytext=(t_vuelo[-1] - 65, h_vuelo[-1] - 12000),
             arrowprops=dict(arrowstyle='->', color='navy'),
             fontweight='bold', color='navy')

    ax.set_xlabel('Tiempo de vuelo [s]',fontweight='bold')
    ax.set_ylabel('Altitud [m]',fontweight='bold')
    ax.set_title('Reconstrucción de la trayectoria',fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend(loc='upper left')

#4_Densidad del aire: #gráfica de los datos obtenidos + puntos de los dados por el modelo atmosférico
#datos dela función
def Densidad():
    ax_slider.set_visible(False)
    ax.scatter(altitudes_tab / 1000, densidades_tab, color='crimson', s=55, zorder=4,
               label='Datos tabulados (Atmósfera estándar)')
    ax.plot(h_vuelo/ 1000, densidad_vuelo, color='navy', lw=2,
            label='Trayectoria interpolada')

    ax.set_xlabel('Altitud (km)', fontweight='bold')
    ax.set_ylabel('Densidad atmosférica (kg/m³)', fontweight='bold')
    ax.set_title('Interpolación 1D: Densidad atmosférica', fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right')
    fig.canvas.draw_idle()
    
#5_aceleración: gráfica de pendiente
#usaremos de datos:
#t=t0
#v=v0
a=np.matmul(v0,D1[1,:,:]).flatten() #tenemos que cortar la matriz de salida a de tal manera que sea un vector y no una matriz
#de lo contrario, da error.
def aceleración():
    ax_slider.set_visible(False) 
    idx_max = np.argmax(a)
    t_max = t0[idx_max]
    a_max = a[idx_max]  
    ax.plot(t0, a, lw=2, color='teal',label='Perfil de aceleración $a(t)$')
    ax.scatter(t_max, a_max, color='crimson', s=60, zorder=5,
               label=f'Máxima aceleración ({a_max:.2f} m/s²)')
    ax.annotate(f'Máx: {a_max:.2f} m/s² (t = {t_max} s)',
                xy=(t_max, a_max),
                xytext=(-190, -15),
                textcoords='offset points',
                arrowprops=dict(arrowstyle='->', color='crimson'),
                fontweight='bold', color='crimson')
    ax.set_xlabel('Instante t (s)',fontweight='bold')
    ax.set_ylabel('Aceleración (m/s²)',fontweight='bold')
    ax.set_title('Aceleración estructural de la aeronave',fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='lower right')
    fig.canvas.draw_idle()

#6_punto crítico: gráfica de barra que resalta cuando se hace 0 (slider)
#usaremos de datos los datos de t que salgan de la función v_vuelo 
elementos_ap6 = {'punto': None, 'linea_v': None, 'texto': None}

def puntos_criticos():
    ax_slider.set_visible(True)   # Mostrar slider para esta gráfica
    t_vals = np.linspace(0, 100, 500)
    v_vals = v_vuelo(t_vals)
    estado['linea'],=ax.plot(t_vals, v_vals, lw=2, color='crimson', label='Velocidad v(t)')
    v_obj = slider.val
    t_crit = my_biseccion(lambda t: v_vuelo(t) - v_obj, 0.0, 100.0)
    
    # Línea horizontal de referencia y punto indicador rojo
    elementos_ap6['linea_v'] = ax.axhline(v_obj, color='gray', linestyle='--', lw=1)
    elementos_ap6['punto'], = ax.plot([t_crit], [v_obj], 'ro', markersize=8, zorder=5, label='Punto crítico')
    
    elementos_ap6['texto'] = ax.text(0.04, 0.88, f'$v_{{target}}$ = {v_obj:.1f} m/s\n$t_{{crit}}$ = {t_crit:.4f} s',transform=ax.transAxes,fontsize=10,verticalalignment='top',bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    ax.set_xlabel('Instante t(s)',fontweight='bold')
    ax.set_ylabel('Velocidad (m/s)',fontweight='bold')
    ax.set_title('Instantes críticos',fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='lower right')
    


#interfaz:
fig, ax = plt.subplots(figsize=(9,5))
plt.subplots_adjust(left=0.33, bottom=0.25)
estado ={'actual':0,'linea':None}
ax_slider = plt.axes([0.33, 0.12, 0.50, 0.03], facecolor='lightgoldenrodyellow')
slider = Slider(ax_slider, 'V_Target', 300, 1000, valinit=v_target)
graficas=[('1.Distribución Masas', masas),('2.Presión Dinámica', Presion_dinamica),('3.Altitud de vuelo',altitud),('4.Densidad atmosférica',Densidad),('5.aceleración',aceleración),('6.Instantes críticos',puntos_criticos)]
botones=[]
def cambiar_a(indice):
    def callback(event=None):
        estado['actual'] = indice
        ax.clear()
        _, funcion = graficas[indice]
        funcion()
        
        for j, b in enumerate(botones):
            b.color = '#a8d5e5' if j == indice else '#e0e0e0'
            b.ax.set_facecolor(b.color)
            
        fig.canvas.draw_idle()
    return callback

def actualizar_slider(val):
    # Actualiza la curva cuando mueves el slider (en la gráfica 2, índice 1)
    if estado['actual'] == 5 and estado['linea'] is not None:
        v_obj = slider.val
        t_crit = my_biseccion(lambda t: v_vuelo(t) - v_obj, 0.0, 100.0)
        elementos_ap6['punto'].set_data([t_crit], [v_obj])
        elementos_ap6['linea_v'].set_ydata([v_obj, v_obj])
        elementos_ap6['texto'].set_text(f'$v_{{target}}$ = {v_obj:.1f} m/s\n$t_{{crit}}$ = {t_crit:.4f} s')
        fig.canvas.draw_idle()

slider.on_changed(actualizar_slider)

for i, (texto, _) in enumerate(graficas):
    ax_btn = plt.axes([0.02, 0.79 - i * 0.12, 0.21, 0.1])
    btn = Button(ax_btn, texto, color='#e0e0e0', hovercolor='#c0d6e4')
    btn.label.set_fontsize(10)
    btn.label.set_fontweight('bold')
    btn.on_clicked(cambiar_a(i))
    botones.append(btn)


cambiar_a(0)()
plt.show()