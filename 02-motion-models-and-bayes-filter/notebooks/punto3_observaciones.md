# Punto 3 - Observaciones sobre el modelo de odometría en ROS

Para analizar el efecto de los parámetros alpha sobre la nube de partículas en RViz, se realizaron cuatro pruebas con distintas configuraciones de ruido.

Las capturas obtenidas muestran diferencias visibles entre los casos:

- **alpha muy bajo**: la nube se mantiene muy concentrada y forma un arco fino, con muy poca dispersión.
- **ruido angular**: la nube sigue una forma curva, pero se abre más alrededor de la zona de giro que en el caso de ruido muy bajo.
- **ruido en traslación**: la nube se mantiene sobre una trayectoria curva, aunque con un grosor mayor que en el caso de menor ruido, con los puntos muy dispersos.
- **ruido alto general**: la nube se vuelve mucho más ancha y desordenada, con puntos más alejados de la trayectoria principal, con la apertura y dispersión de los dos casos previos.

En conjunto, las imágenes muestran que al aumentar los parámetros de ruido la incertidumbre sobre la pose futura del robot crece, y eso se refleja en una nube de partículas más dispersa.