import os
import random
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np


# --- 1. DISJOINT SET UNION (DSU) CLASS ---
# This structure manages the segments efficiently.
# It allows us to check if two pixels are in the same segment (find)
# and merge them (union) almost instantly.
class DisjointSet:
    def __init__(self, n_elements):
        # Initially, every pixel is its own segment (Eq 5.4 in notes)
        self.parent = list(range(n_elements))
        self.size = [1] * n_elements

    def find(self, i):
        # Find the root representative of the segment
        if self.parent[i] == i:
            return i
        # Path compression: point directly to the root for speed next time
        self.parent[i] = self.find(self.parent[i])
        return self.parent[i]

    def union(self, i, j):
        # Merge two segments together
        root_i = self.find(i)
        root_j = self.find(j)

        if root_i != root_j:
            # Attach smaller tree to larger tree to keep structure flat
            if self.size[root_i] < self.size[root_j]:
                root_i, root_j = root_j, root_i
            self.parent[root_j] = root_i
            self.size[root_i] += self.size[root_j]
            return True  # Merge happened
        return False  # Already merged


# --- 2. MAIN ALGORITHM ---
def segment_image(image_path, tau=15):
    print(f"\n--- Starting Segmentation on '{image_path}' (Tau={tau}) ---")

    # 1. Load Image
    # We load in Grayscale because Eq 5.2 uses simple intensity difference: |f(xi) - f(xj)|
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print("Error: Image not found. Please check the path.")
        return

    h, w = img.shape
    n_pixels = h * w
    print(f"Image loaded: {w}x{h} pixels.")

    # 2. Build Graph (Edges)
    # We flatten the 2D grid to 1D: index = y * w + x
    print("Building graph edges...")
    edges = []

    # Pre-flatten image for fast access
    flat_img = img.flatten().astype(np.int16)

    t0 = time.time()
    # Iterate over every pixel to find neighbors (Eq 5.1)
    # We only need to look Forward (Right, Down, Down-Right) to create unique undirected edges
    for y in range(h):
        for x in range(w):
            u = y * w + x

            # Neighbor 1: Right (x+1, y)
            if x < w - 1:
                v = y * w + (x + 1)
                diff = abs(flat_img[u] - flat_img[v])
                edges.append((diff, u, v))

            # Neighbor 2: Down (x, y+1)
            if y < h - 1:
                v = (y + 1) * w + x
                diff = abs(flat_img[u] - flat_img[v])
                edges.append((diff, u, v))

            # Neighbor 3: Diagonal Down-Right (x+1, y+1)
            if x < w - 1 and y < h - 1:
                v = (y + 1) * w + (x + 1)
                diff = abs(flat_img[u] - flat_img[v])
                edges.append((diff, u, v))

    print(f"Graph constructed with {len(edges)} edges in {time.time() - t0:.2f}s.")

    # 3. Sort Edges (Eq 5.5)
    print("Sorting edges by weight...")
    edges.sort(key=lambda x: x[0])

    # 4. Merge Segments (The Core Logic - Eq 5.6)
    print("Merging segments...")
    dsu = DisjointSet(n_pixels)

    for weight, u, v in edges:
        # The Simplified Threshold logic:
        # If weight is greater than Tau, we STOP merging (or just skip).
        # Since edges are sorted, we can actually 'break' if we want strictly <= Tau,
        # but iterating through is safer if logic changes.
        if weight > tau:
            continue

        # DSU.union automatically checks "if c(ni) != c(nj)" internally
        dsu.union(u, v)

    # 5. Reconstruct & Count
    print("Reconstructing segmented image...")

    # Create a random color for each segment root
    colors = {}
    segment_counts = {}
    output_img = np.zeros((h, w, 3), dtype=np.uint8)

    for y in range(h):
        for x in range(w):
            idx = y * w + x
            root = dsu.find(idx)

            if root not in colors:
                colors[root] = (
                    random.randint(0, 255),
                    random.randint(0, 255),
                    random.randint(0, 255),
                )
                segment_counts[root] = 0

            output_img[y, x] = colors[root]
            segment_counts[root] += 1

    # --- Print Statistics ---
    print(f"\nTotal Segments Found: {len(segment_counts)}")

    # Sort segments by size
    sorted_segs = sorted(segment_counts.items(), key=lambda item: item[1], reverse=True)
    print("Top 5 Largest Segments (Pixel Counts):")
    for i in range(min(5, len(sorted_segs))):
        seg_id, count = sorted_segs[i]
        print(f"  Segment {seg_id}: {count} pixels ({count / n_pixels * 100:.1f}%)")

    # Save and Show
    output_filename = f"segmented_tau{tau}.png"
    cv2.imwrite(output_filename, output_img)
    print(f"Result saved to {output_filename}")

    # Simple display
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.title("Original")
    plt.imshow(img, cmap="gray")
    plt.axis("off")
    plt.subplot(1, 2, 2)
    plt.title(f"Segmented (Tau={tau})")
    plt.imshow(cv2.cvtColor(output_img, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    # plt.show() 
    plt.close()


if __name__ == "__main__":
    target_image = "license_plate.jpg"
    if not os.path.exists(target_image):
        if os.path.exists("test_image.jpg"):
            target_image = "test_image.jpg"
        else:
            print("No image found to segment.")
            exit()

    # Run for multiple Tau values to compare
    for t in [1, 3, 5, 10, 15, 20, 30, 50]:
        segment_image(target_image, tau=t)
