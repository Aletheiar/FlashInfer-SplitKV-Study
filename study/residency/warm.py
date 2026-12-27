from loader import load
for k in ("plain","mirror","diagnose","record"):
    print(k,load(k)[2],flush=True)
