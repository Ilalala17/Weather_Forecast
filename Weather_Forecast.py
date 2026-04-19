import numpy as np
from mpi4py import MPI
import threading
import time

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

ROWS = 20
COLS = 20
ITERASI = 5

def update_row(grid, row_start, row_end):
    rows, cols = grid.shape
    new_grid = grid.copy()
    for i in range(row_start, row_end):
        for j in range(cols):
            atas  = grid[i-1][j] if i > 0      else grid[i][j]
            bawah = grid[i+1][j] if i < rows-1 else grid[i][j]
            kiri  = grid[i][j-1] if j > 0      else grid[i][j]
            kanan = grid[i][j+1] if j < cols-1 else grid[i][j]
            rata_rata      = (atas + bawah + kiri + kanan) / 4.0
            gangguan       = np.random.uniform(-0.5, 0.5)
            new_grid[i][j] = rata_rata + gangguan
    return new_grid

def guided_scheduling(total_baris, jumlah_worker, min_chunk=1):
    chunks = []
    sisa   = total_baris
    start  = 0
    while sisa > 0:
        chunk = max(sisa // jumlah_worker, min_chunk)
        chunk = min(chunk, sisa)
        chunks.append((start, start + chunk))
        start += chunk
        sisa  -= chunk
    return chunks

def proses_dengan_thread(grid, row_start, row_end):
    """Bagi tugas ke 2 thread di dalam worker"""
    hasil_thread = {}

    def worker_thread(g, rs, re, tid):
        hasil_thread[tid] = update_row(g, rs, re)

    mid = (row_start + row_end) // 2

    t_a = threading.Thread(target=worker_thread, args=(grid, row_start, mid, 'A'))
    t_b = threading.Thread(target=worker_thread, args=(grid, mid, row_end, 'B'))

    t_a.start()
    t_b.start()
    t_a.join()
    t_b.join()

    hasil = grid.copy()
    hasil[row_start:mid]  = hasil_thread['A'][row_start:mid]
    hasil[mid:row_end]    = hasil_thread['B'][mid:row_end]
    return hasil

if rank == 0:
    # --- MASTER ---
    np.random.seed(42)
    grid = np.random.uniform(20.0, 40.0, (ROWS, COLS))

    print("=" * 55)
    print("   WEATHER FORECAST — MPI + THREAD + GUIDED SCHEDULING")
    print("=" * 55)
    print(f"  Grid        : {ROWS}x{COLS}")
    print(f"  Worker      : {size - 1}")
    print(f"  Iterasi     : {ITERASI}")
    print("=" * 55)

    statistik = []
    for iterasi in range(ITERASI):
        print(f"\n  [Iterasi {iterasi+1}/{ITERASI}]")

        jadwal = guided_scheduling(ROWS, size - 1)

        data_worker = [None]
        for s, e in jadwal[:size-1]:
            data_worker.append({
                'grid'      : grid,
                'row_start' : s,
                'row_end'   : e
            })

        tugas = comm.scatter(data_worker, root=0)

        hasil_semua = comm.gather(None, root=0)

        # Kumpulkan hasil dari worker dan update grid
        for i, hasil in enumerate(hasil_semua):
            if hasil is not None:
                s = hasil['row_start']
                e = hasil['row_end']
                grid[s:e] = hasil['grid'][s:e]

        # Reduce: hitung suhu rata-rata global
        suhu_lokal  = np.array([grid.mean()])
        suhu_global = comm.reduce(suhu_lokal, op=MPI.SUM, root=0)
        rata_global = suhu_global[0] / size

        statistik.append(rata_global)
        print(f"  Suhu rata-rata global: {rata_global:.2f}°C")

    print("\n" + "=" * 55)
    print("  SIMULASI SELESAI!")
    print("=" * 55)

    np.save('grid_akhir.npy', grid)
    np.save('statistik.npy', np.array(statistik))

else:
    # --- WORKER ---
    for iterasi in range(ITERASI):

        tugas = comm.scatter(None, root=0)

        if tugas is not None:
            g  = tugas['grid']
            rs = tugas['row_start']
            re = tugas['row_end']

            print(f"    [Worker {rank}] iterasi {iterasi+1}: "
                  f"ngerjain baris {rs}-{re-1} dengan 2 thread")

            hasil_grid = proses_dengan_thread(g, rs, re)

            comm.gather({
                'grid'      : hasil_grid,
                'row_start' : rs,
                'row_end'   : re
            }, root=0)

        else:
            comm.gather(None, root=0)

        suhu_lokal = np.array([tugas['grid'].mean()]) if tugas else np.array([0.0])
        comm.reduce(suhu_lokal, op=MPI.SUM, root=0)
