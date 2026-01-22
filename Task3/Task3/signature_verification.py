import os
import numpy as np
import glob

# --- 1. DATA STRUCTURES ---

class Point:
    def __init__(self, x, y, t, s):
        self.x = int(x)
        self.y = int(y)
        self.t = int(t)
        self.s = int(s) # Button status: 0 (Pen Up) or 1 (Pen Down)

class Signature:
    def __init__(self, points, filename=""):
        self.filename = filename
        self.points = points
        self.strokes = self._extract_strokes()
        self.string_sequence = [self._stroke_to_string(st) for st in self.strokes]

    def _extract_strokes(self):
        """Divides points into strokes based on Pen Down (s=1)."""
        strokes = []
        current_stroke = []
        
        for p in self.points:
            if p.s == 1:
                current_stroke.append(p)
            else:
                if current_stroke: # End of a stroke
                    strokes.append(current_stroke)
                    current_stroke = []
        
        if current_stroke:
            strokes.append(current_stroke)
        return strokes

    def _stroke_to_string(self, stroke):
        """
        Converts a list of points (stroke) into a string of extrema symbols.
        Symbols: 'a' (xmin), 'b' (xmax), 'c' (ymin), 'd' (ymax)
        """
        if len(stroke) < 3:
            return ""

        x_vals = [p.x for p in stroke]
        y_vals = [p.y for p in stroke]
        
        extrema = [] 

        def find_local_extrema(values, label_min, label_max):
            found = []
            for i in range(1, len(values) - 1):
                if values[i-1] < values[i] > values[i+1]:
                    found.append((i, label_max))
                if values[i-1] > values[i] < values[i+1]:
                    found.append((i, label_min))
            return found

        extrema.extend(find_local_extrema(x_vals, 'a', 'b'))
        extrema.extend(find_local_extrema(y_vals, 'c', 'd'))
        extrema.sort(key=lambda x: x[0])

        return "".join([e[1] for e in extrema])

# --- 2. ALGORITHMS (LEVENSHTEIN) ---

def inner_levenshtein(s1, s2):
    m, n = len(s1), len(s2)
    dp = np.zeros((m + 1, n + 1), dtype=int)
    for i in range(m + 1): dp[i, 0] = i
    for j in range(n + 1): dp[0, j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if s1[i-1] == s2[j-1] else 1
            dp[i, j] = min(dp[i-1, j] + 1, dp[i, j-1] + 1, dp[i-1, j-1] + cost)
    return dp[m, n]

def outer_levenshtein(sig1, sig2):
    """
    Adapted Levenshtein distance between two Signatures.
    """
    seq1 = sig1.string_sequence
    seq2 = sig2.string_sequence
    m, n = len(seq1), len(seq2)
    D = np.zeros((m + 1, n + 1), dtype=float)

    D[0, 0] = 0
    for i in range(1, m + 1): D[i, 0] = D[i-1, 0] + len(seq1[i-1])
    for j in range(1, n + 1): D[0, j] = D[0, j-1] + len(seq2[j-1])

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            del_cost = len(seq1[i-1])
            ins_cost = len(seq2[j-1])
            sub_cost = inner_levenshtein(seq1[i-1], seq2[j-1])
            D[i, j] = min(D[i-1, j] + del_cost, D[i, j-1] + ins_cost, D[i-1, j-1] + sub_cost)

    len_sig1 = sum(len(s) for s in seq1)
    len_sig2 = sum(len(s) for s in seq2)
    if len_sig1 + len_sig2 == 0: return 0.0
    
    return D[m, n] / (len_sig1 + len_sig2) # Normalized Distance (NLD)

# --- 3. UTILITIES ---

def load_signature(filepath):
    points = []
    with open(filepath, 'r') as f:
        # Skip header line usually found in SVC2004 format (first line is count)
        lines = f.readlines()
        start_idx = 1 if len(lines[0].split()) == 1 else 0
        
        for line in lines[start_idx:]:
            parts = line.strip().split()
            if len(parts) >= 2: # At least x and y
                # Handle varying file formats. Assuming X Y T BUTTON or X Y
                x, y = parts[0], parts[1]
                t = parts[2] if len(parts) > 2 else 0
                s = parts[3] if len(parts) > 3 else 1 # Default to pen down if missing
                points.append(Point(x, y, t, s))
    return Signature(points, os.path.basename(filepath))

def generate_advanced_dummy_data():
    """
    Generates a full synthetic dataset for User 1:
    - 20 Genuine Signatures (U1S1.TXT to U1S20.TXT)
    - 20 Forgery Signatures (U1F21.TXT to U1F40.TXT)
    """
    if not os.path.exists("data"):
        os.makedirs("data")
    
    print("Generating synthetic dataset (20 Genuine, 20 Forgeries)...")
    
    # Base pattern for Genuine: Down-Up-Down ("N" shape)
    base_gen = [
        (100, 200), (110, 150), (120, 100), # Down
        (130, 150), (140, 200),             # Up
        (150, 150), (160, 100)              # Down
    ]
    
    # Base pattern for Forgery: Flat Line
    base_forg = [
        (100, 200), (110, 200), (120, 200),
        (130, 200), (140, 200), (150, 200), (160, 200)
    ]

    def save_sig(filename, pattern, variation=0):
        lines = [f"{len(pattern)}"] # Header
        for i, (x, y) in enumerate(pattern):
            # Add slight random noise to simulate natural variation
            nx = x + np.random.randint(-variation, variation+1)
            ny = y + np.random.randint(-variation, variation+1)
            lines.append(f"{nx} {ny} {i*10} 1")
        with open(f"data/{filename}", "w") as f:
            f.write("\n".join(lines))

    # Generate 20 Genuine (Low variation = 2)
    for i in range(1, 21):
        save_sig(f"U1S{i}.TXT", base_gen, variation=2)
        
    # Generate 20 Forgeries (High variation, different shape)
    for i in range(1, 21):
        save_sig(f"U1F{i+20}.TXT", base_forg, variation=5)

# --- 4. MAIN EXPERIMENT ---

def run_experiment():
    # 1. Setup Data - ALWAYS check if we need to generate data first
    # This ensures the 40 files exist before we try to load them
    generate_advanced_dummy_data() 
    
    print("\n--- Loading Dataset ---")
    # Load 20 Genuine
    gen_files = sorted([f"data/U1S{i}.TXT" for i in range(1, 21)])
    genuine_sigs = [load_signature(f) for f in gen_files]
    
    # Load 20 Forgeries
    forg_files = sorted([f"data/U1F{i+20}.TXT" for i in range(1, 21)])
    forgery_sigs = [load_signature(f) for f in forg_files]
    
    # 2. Enrollment Phase (Training)
    # Use first 5 Genuine signatures to create Reference
    # Simple approach: Find the one signature that is "closest" to the other 4
    print("Enrollment: Using first 5 genuine signatures as reference pool...")
    enrollment_set = genuine_sigs[:5]
    best_ref_sig = None
    min_avg_dist = float('inf')
    
    for cand in enrollment_set:
        dist_sum = 0
        for other in enrollment_set:
            if cand != other:
                nld = outer_levenshtein(cand, other)
                dist_sum += nld
        avg = dist_sum / 4
        if avg < min_avg_dist:
            min_avg_dist = avg
            best_ref_sig = cand
            
    print(f"Reference Signature Selected: {best_ref_sig.filename}")

    # 3. Comparison Phase
    # We compare Reference vs (Remaining 15 Genuine + 20 Forgeries)
    test_genuine = genuine_sigs[5:]
    test_forgery = forgery_sigs
    
    gen_scores = []
    for sig in test_genuine:
        gen_scores.append(outer_levenshtein(best_ref_sig, sig))
        
    forg_scores = []
    for sig in test_forgery:
        forg_scores.append(outer_levenshtein(best_ref_sig, sig))
        
    print(f"\nAvg Distance (Genuine): {np.mean(gen_scores):.4f}")
    print(f"Avg Distance (Forgery): {np.mean(forg_scores):.4f}")

    # 4. Performance Evaluation (FAR / FRR)
    print("\n--- Performance Evaluation (FAR / FRR) ---")
    print(f"{'Threshold':<10} | {'FAR (%)':<10} | {'FRR (%)':<10}")
    print("-" * 36)
    
    thresholds = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
    
    for t in thresholds:
        # False Rejection: Genuine signature > Threshold (Rejected)
        fr = sum(1 for s in gen_scores if s > t)
        frr = (fr / len(gen_scores)) * 100
        
        # False Acceptance: Forgery signature <= Threshold (Accepted)
        fa = sum(1 for s in forg_scores if s <= t)
        far = (fa / len(forg_scores)) * 100
        
        print(f"{t:<10.2f} | {far:<10.2f} | {frr:<10.2f}")

if __name__ == "__main__":
    run_experiment()