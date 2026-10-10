import sympy as sp

def dh_matrix(a, alpha, d, theta):
    ct = sp.cos(theta)
    st = sp.sin(theta)
    ca = sp.cos(alpha)
    sa = sp.sin(alpha)
    
    return sp.Matrix([
        [ct, -st*ca,  st*sa, a*ct],
        [st,  ct*ca, -ct*sa, a*st],
        [ 0,     sa,     ca,    d],
        [ 0,      0,      0,    1]
    ])

def print_fk_formulas():
    # 1. Deklarasi variabel simbolik (sudut)
    t1, t2, t3 = sp.symbols('theta1 theta2 theta3')
    
    # 2. Parameter DH sesuai logika sebelumnya
    # T01: rotasi t1, d=0.35, alpha=-pi/2
    T01 = dh_matrix(0, -sp.pi/2, 0.35, t1)
    
    # T12: rotasi t2 (offset -45 deg), a=0.28, d=0.08
    T12 = dh_matrix(0.28, 0, 0.08, t2 - sp.pi/4)
    
    # T23: rotasi t3 (offset +45 deg), a=0.28, d=0.04
    T23 = dh_matrix(0.28, 0, 0.04, t3 + sp.pi/4)
    
    # Tip: d=0.03
    T_tip = dh_matrix(0, 0, 0.03, 0)
    
    # 3. Kalikan semua matriks (Total Transformasi)
    T_total = T01 * T12 * T23 * T_tip
    
    # 4. Ekstrak baris translasi (X, Y, Z) dan sederhanakan bentuk aljabarnya
    x = sp.simplify(T_total[0, 3])
    y = sp.simplify(T_total[1, 3])
    z = sp.simplify(T_total[2, 3])
    
    # 5. Cetak Hasil
    print("="*50)
    print("RUMUS FORWARD KINEMATICS (SIMBOLIK)")
    print("="*50)
    print(f"\nPx = {x}")
    print(f"\nPy = {y}")
    print(f"\nPz = {z}")
    print("\n" + "="*50)

if __name__ == "__main__":
    print_fk_formulas()