#!/bin/bash

echo "=========================================="
echo "EJECUTANDO SERIAL Y MPI"
echo "=========================================="

# Crear directorio output si no existe
mkdir -p output

# Compilar programas
echo "Compilando programas..."

# Compilar serial
if [ -f "src/serial/serial.cpp" ]; then
    g++ -O3 -std=c++17 src/serial/serial.cpp -o src/serial/serial
    if [ $? -eq 0 ]; then
        echo "✓ Serial compilado correctamente"
    else
        echo "✗ Error compilando serial"
        exit 1
    fi
fi

# Compilar MPI
if [ -f "src/mpi/mpi.cpp" ]; then
    mpic++ -O3 -std=c++17 src/mpi/mpi.cpp -o src/mpi/mpi
    if [ $? -eq 0 ]; then
        echo "✓ MPI compilado correctamente"
    else
        echo "✗ Error compilando MPI"
        exit 1
    fi
fi

# Limpiar archivo de tiempos anterior
rm -f output/tiempos.txt

# Ejecutar versión serial
echo ""
echo "EJECUTANDO VERSIÓN SERIAL..."
./src/serial/serial libros/*.txt
if [ $? -eq 0 ]; then
    echo "✓ Serial ejecutado correctamente"
else
    echo "✗ Error en ejecución serial"
fi

# Ejecutar MPI con diferentes procesos
for processes in 2 4 6 8; do
    echo ""
    echo "EJECUTANDO MPI CON $processes PROCESOS..."
    mpirun -np $processes ./src/mpi/mpi libros/*.txt
    if [ $? -eq 0 ]; then
        echo "✓ MPI con $processes procesos ejecutado correctamente"
    else
        echo "✗ Error en ejecución MPI con $processes procesos"
    fi
done

echo ""
echo "=========================================="
echo "EJECUCIÓN COMPLETADA"
echo "=========================================="
echo "Archivos generados en output/:"
ls -la output/
echo ""
echo "Contenido de tiempos.txt:"
cat output/tiempos.txt