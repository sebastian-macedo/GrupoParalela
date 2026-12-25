# Multiplicación de matrices en paralelo

Programa en C++ con OpenMP que mide cuánto se acelera una multiplicación de matrices al repartirla entre varios hilos y al cambiar el orden de los bucles.

Juntar los dos cambios reduce el tiempo de 1,46 s a 0,09 s: unas 16 veces menos.

## Resultados

Matrices de 1024 × 1024, mediana de cinco repeticiones, en un Intel i7-8700 (6 núcleos, 12 hilos):

| Hilos | Orden original (i-j-k) | Aceleración | Orden i-k-j | Aceleración |
|---|---|---|---|---|
| 1 | 1,461 s | 1,00× | 0,526 s | 1,00× |
| 2 | 0,802 s | 1,82× | 0,318 s | 1,66× |
| 4 | 0,582 s | 2,51× | 0,179 s | 2,94× |
| 8 | 0,466 s | 3,14× | 0,113 s | 4,65× |
| 12 | 0,820 s | 1,78× | 0,088 s | 5,99× |

- **El orden de los bucles importa tanto como los hilos.** Con un solo hilo, i-k-j ya es 2,8 veces más rápido, porque recorre la memoria de forma continua.
- **Más hilos no siempre ayudan.** Con el orden original, 12 hilos rinden peor que 8. Lo más probable es que compitan por la memoria caché.

Los tiempos cambian según el equipo y la corrida.

## Cómo ejecutarlo

```bash
g++ -O2 -fopenmp -o matrices matrices.cpp
./matrices --prueba    # comprueba los resultados
./matrices 1024 5      # tamaño y repeticiones
```

La prueba compara un producto calculado a mano, la matriz identidad y las versiones paralelas contra la secuencial. Durante la medición también se verifica cada resultado.

## Origen

Trabajo en grupo del curso de Programación Paralela (UNSAAC, 2020). La versión original multiplicaba matrices de 4 × 4 con un `parallel for`. En diciembre de 2026 se agregaron el tamaño variable, el segundo orden de bucles, las mediciones y las pruebas.
