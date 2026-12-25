// Multiplicación de matrices cuadradas con OpenMP: orden i-j-k frente a i-k-j.
// Uso: ./matrices [n] [repeticiones]   |   ./matrices --prueba
#include <omp.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

using Matriz = std::vector<int>;  // n*n elementos contiguos, por filas

// Orden original i-j-k: B se recorre por columnas (mal uso de la caché).
Matriz multiplicar_ijk(const Matriz& A, const Matriz& B, int n, int hilos) {
    Matriz C(A.size(), 0);
#pragma omp parallel for schedule(static) num_threads(hilos)
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            int suma = 0;
            for (int k = 0; k < n; k++) suma += A[i * n + k] * B[k * n + j];
            C[i * n + j] = suma;
        }
    return C;
}

// Orden i-k-j: B y C se recorren por filas (accesos contiguos).
Matriz multiplicar_ikj(const Matriz& A, const Matriz& B, int n, int hilos) {
    Matriz C(A.size(), 0);
#pragma omp parallel for schedule(static) num_threads(hilos)
    for (int i = 0; i < n; i++)
        for (int k = 0; k < n; k++) {
            const int a = A[i * n + k];
            for (int j = 0; j < n; j++) C[i * n + j] += a * B[k * n + j];
        }
    return C;
}

// Valores de 1 a 4; la misma semilla produce la misma matriz.
Matriz aleatoria(int n, unsigned semilla) {
    std::mt19937 generador(semilla);
    Matriz M(static_cast<size_t>(n) * n);
    for (int& x : M) x = static_cast<int>(generador() % 4) + 1;
    return M;
}

void comprobar(bool condicion, const char* que) {
    if (!condicion) {
        std::fprintf(stderr, "FALLO: %s\n", que);
        std::exit(1);
    }
}

void prueba() {
    const int varios = std::max(2, omp_get_max_threads());
    const Matriz a = {1, 2, 3, 4}, b = {5, 6, 7, 8}, esperado = {19, 22, 43, 50};
    for (auto f : {multiplicar_ijk, multiplicar_ikj})
        for (int hilos : {1, varios}) {
            comprobar(f(a, b, 2, hilos) == esperado, "producto 2x2 calculado a mano");
            const int n = 5;
            const Matriz M = aleatoria(n, 1);
            Matriz I(n * n, 0);
            for (int i = 0; i < n; i++) I[i * n + i] = 1;
            comprobar(f(M, I, n, hilos) == M && f(I, M, n, hilos) == M, "identidad");
        }
    for (int n : {1, 7, 64, 129}) {
        const Matriz A = aleatoria(n, 1), B = aleatoria(n, 2);
        const Matriz referencia = multiplicar_ijk(A, B, n, 1);
        for (int hilos : {1, 2, 3, varios}) {
            comprobar(multiplicar_ijk(A, B, n, hilos) == referencia, "i-j-k paralelo");
            comprobar(multiplicar_ikj(A, B, n, hilos) == referencia, "i-k-j");
        }
    }
    std::puts("Todo correcto");
}

int leer_entero(const char* texto, int maximo, const char* nombre) {
    char* fin = nullptr;
    errno = 0;
    const long valor = std::strtol(texto, &fin, 10);
    if (errno || fin == texto || *fin || valor < 1 || valor > maximo) {
        std::fprintf(stderr, "%s debe ser un entero entre 1 y %d (se recibió \"%s\")\n",
                     nombre, maximo, texto);
        std::fprintf(stderr, "Uso: ./matrices [n] [repeticiones] | ./matrices --prueba\n");
        std::exit(2);
    }
    return static_cast<int>(valor);
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--prueba") {
        prueba();
        return 0;
    }
    if (argc > 3) {
        std::fprintf(stderr, "Uso: ./matrices [n] [repeticiones] | ./matrices --prueba\n");
        return 2;
    }
    // Con n <= 10000 los índices y las sumas (como mucho 16*n) caben en un int.
    const int n = argc > 1 ? leer_entero(argv[1], 10000, "n") : 1024;
    const int repeticiones = argc > 2 ? leer_entero(argv[2], 1000, "repeticiones") : 3;

    const int maximo = omp_get_max_threads();
    std::vector<int> lista_hilos;
    for (int h = 1; h < maximo; h *= 2) lista_hilos.push_back(h);
    lista_hilos.push_back(maximo);

    const Matriz A = aleatoria(n, 1), B = aleatoria(n, 2);
    Matriz referencia;  // resultado secuencial i-j-k

    std::printf("n = %d, repeticiones = %d, hilos máximos = %d\n\n", n, repeticiones, maximo);
    std::printf("Algoritmo  Hilos  Mediana (s)  Aceleración  Eficiencia\n");
    struct { const char* nombre; decltype(&multiplicar_ijk) f; } algoritmos[] = {
        {"i-j-k", multiplicar_ijk}, {"i-k-j", multiplicar_ikj}};
    for (const auto& alg : algoritmos) {
        double base = 0;
        for (int hilos : lista_hilos) {
            std::vector<double> tiempos;
            for (int r = 0; r < repeticiones; r++) {
                const double inicio = omp_get_wtime();
                const Matriz C = alg.f(A, B, n, hilos);
                tiempos.push_back(omp_get_wtime() - inicio);
                // El primer resultado (i-j-k, 1 hilo) es la referencia de todos los demás.
                if (referencia.empty()) referencia = C;
                comprobar(C == referencia, "un resultado difiere del secuencial");
            }
            std::sort(tiempos.begin(), tiempos.end());
            const size_t m = tiempos.size() / 2;
            const double mediana =
                tiempos.size() % 2 ? tiempos[m] : (tiempos[m - 1] + tiempos[m]) / 2;
            if (hilos == 1) base = mediana;
            std::printf("%-9s  %5d  %11.4f  %10.2fx  %9.0f%%\n", alg.nombre, hilos, mediana,
                        base / mediana, 100 * base / mediana / hilos);
        }
    }
    return 0;
}
