# TP6 - ICP y Planeamiento de Trayectorias

Trabajo practico de I402 - Principios de la Robotica Autonoma.

La parte implementada en este framework corresponde a planeamiento de caminos sobre un mapa de ocupacion 2D. Se completo el archivo principal provisto por la catedra, `planning_framework/planning_framework.py`, manteniendo la estructura original y agregando una interfaz por linea de comandos para poder reproducir los graficos.

## Como correr

Desde la raiz del TP, ejecutar:

```bash
MPLBACKEND=Agg python3 -B planning_framework/planning_framework.py --algorithm all --no-show --results-dir resultados
```

Para ejecutar un algoritmo puntual:

```bash
python3 -B planning_framework/planning_framework.py --algorithm dijkstra
python3 -B planning_framework/planning_framework.py --algorithm astar --heuristic-weight 1
python3 -B planning_framework/planning_framework.py --algorithm thetastar
python3 -B planning_framework/planning_framework.py --algorithm rrt --seed 0
python3 -B planning_framework/planning_framework.py --algorithm rrtstar --seed 0
```

Si se corre sin `--algorithm`, queda disponible el selector interactivo original.
RRT* usa 2500 iteraciones por defecto para mantener un tiempo de ejecucion razonable. Se puede probar su comportamiento any-time aumentando el limite, por ejemplo:

```bash
python3 -B planning_framework/planning_framework.py --algorithm rrtstar --seed 0 --rrtstar-nodes 5000
```

En la computadora usada para las pruebas, `rrtstar --no-show` tardo aproximadamente 9 segundos y la corrida completa con `--algorithm all --no-show` tardo aproximadamente 17 segundos.

## Implementacion

Se implementaron:

- Campos Potenciales Artificiales: fuerza atractiva lineal hacia la meta y fuerza repulsiva de obstaculos dentro de una distancia de influencia.
- Dijkstra: vecinos con 8-conectividad, costo de arco, rechazo de obstaculos, penalizacion por ocupacion y actualizacion de costos/predecesores.
- A*: heuristica euclidiana, actualizacion de costos y parametro `--heuristic-weight` para probar pesos 1, 2, 5 y 10.
- Theta*: uso de linea de vision con Bresenham y salto any-angle desde el padre del nodo cuando hay visibilidad directa.
- RRT: muestreo aleatorio, busqueda del nodo mas cercano, extension con paso maximo y chequeo de colision.
- RRT*: Choose Parent, Rewire y conservacion del mejor camino a la meta hasta terminar las iteraciones.

Use `occ >= 0.4` como umbral de obstaculo, que es el valor sugerido por el framework. Es una decision conservadora: las celdas desconocidas o dudosas no se atraviesan. Para las celdas libres, el costo de arista incluye una penalizacion suave por ocupacion, asi el planificador prefiere zonas mas despejadas aunque la distancia sea parecida.

## Resultados

Los graficos finales quedan en `resultados/`:

- `apf.jpg`
- `dijkstra.jpg`
- `astar_w1.jpg`, `astar_w2.jpg`, `astar_w5.jpg`, `astar_w10.jpg`
- `theta_star.jpg`
- `rrt_seed_0.jpg`, `rrt_seed_1.jpg`, `rrt_seed_2.jpg`
- `rrt_star_seed_0.jpg`
- `metricas.csv`

Resumen de la corrida final:

| Algoritmo | Llega | Longitud | Expandidos / nodos | Comentario |
| --- | --- | ---: | ---: | --- |
| APF | No | 39.00 | 79 pasos | Queda en minimo local |
| Dijkstra | Si | 71.36 | 2294 expandidos | Camino optimo en la grilla con el costo definido |
| A* h=1 | Si | 71.36 | 1351 expandidos | Misma solucion que Dijkstra, menos expansion |
| A* h=2 | Si | 73.94 | 306 expandidos | Mas rapido, ya no garantiza optimalidad |
| A* h=5 | Si | 76.18 | 181 expandidos | Mas greediness, camino mas largo |
| A* h=10 | Si | 99.60 | 154 expandidos | Muy dirigido a la meta, peor camino |
| Theta* | Si | 65.75 | 1169 expandidos | Mas corto por permitir segmentos any-angle |
| RRT seed 0 | Si | 102.28 | 1526 nodos | Camino valido pero erratico |
| RRT seed 1 | Si | 91.40 | 315 nodos | Otra corrida, otro arbol |
| RRT seed 2 | Si | 89.46 | 236 nodos | Muestra la variabilidad de RRT |
| RRT* seed 0 | Si | 65.88 | 2049 nodos | Mejora el costo mediante rewire |

## Respuestas conceptuales

En APF, un minimo local aparece cuando la suma de fuerzas queda cerca de cero en un punto que no es la meta. En este mapa ocurre: la atraccion hacia el objetivo y la repulsion de obstaculos terminan equilibrandose antes de llegar.

Para que A* sea optimo, la heuristica debe ser admisible, es decir, no sobreestimar el costo real restante. Tambien conviene que sea consistente: moverse de un nodo a un vecino mas la heuristica del vecino no deberia ser menor que la heuristica del nodo actual. La distancia euclidiana cumple esto para el costo geometrico base. Al multiplicarla por 2, 5 o 10, A* expande menos nodos, pero pierde garantia de optimalidad y puede devolver caminos mas largos.

Bresenham recorre las celdas que atraviesa una recta usando operaciones enteras simples. Es eficiente para grillas porque evita muestreos densos con floats y permite chequear linea de vision celda por celda.

Theta* mejora a A* porque no obliga a que el camino final siga saltos de 45 grados de la grilla. Cuando hay linea de vision, conecta un nodo con el padre de su padre, generando segmentos rectos mas largos y una trayectoria mas corta.

RRT cambia entre corridas porque depende de muestras aleatorias. Puede tener dificultad en pasillos estrechos o zonas donde es poco probable muestrear puntos utiles. El camino clasico suele quedar en zigzag porque el arbol crece explorando rapidamente, no optimizando la geometria del camino. Aunque se agreguen muchas muestras, RRT no garantiza converger al camino optimo.

RRT* corrige esa limitacion parcialmente: al agregar un nodo elige el mejor padre cercano y despues recablea vecinos si pasar por el nodo nuevo baja el costo. Por eso es any-time: puede devolver un camino cuando ya encontro la meta, pero si se lo deja iterar mas, el costo puede seguir mejorando.
