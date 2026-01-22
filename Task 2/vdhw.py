import cv2 # Import OpenCV library for image processing
import numpy as np # Import NumPy for numerical operations and array handling
import matplotlib.pyplot as plt # Import Matplotlib for plotting and displaying images
import random # Import random module to generate random numbers (for colors)
import time # Import time module to measure how long parts of the code take
import os # Import os module to interact with the operating system (check files)

# --- 1. DISJOINT SET UNION (DSU) CLASS ---
# This structure manages the segments efficiently.
# It allows us to check if two pixels are in the same segment (find)
# and merge them (union) almost instantly.
class DisjointSet:
    def __init__(self, n_elements):
        # Initially, every pixel is its own segment (Eq 5.4 in notes)
        self.parent = list(range(n_elements)) # Create a list where each element is its own parent initially
        self.size = [1] * n_elements # Initialize the size of each segment to 1

    def find(self, i):
        # Find the root representative of the segment
        if self.parent[i] == i: # Check if the element is its own parent (it's the root)
            return i # Return the index as it constitutes the root
        # Path compression: point directly to the root for speed next time
        self.parent[i] = self.find(self.parent[i]) # Recursively find root and update parent pointer
        return self.parent[i] # Return the found root

    def union(self, i, j):
        # Merge two segments together
        root_i = self.find(i) # Find the root of the first element
        root_j = self.find(j) # Find the root of the second element

        if root_i != root_j: # Only merge if they are in different segments
            # Attach smaller tree to larger tree to keep structure flat
            if self.size[root_i] < self.size[root_j]: # Check which segment is smaller
                root_i, root_j = root_j, root_i # Swap so root_i is always the larger one
            self.parent[root_j] = root_i # Make the smaller root point to the larger root
            self.size[root_i] += self.size[root_j] # Add the size of the smaller segment to the larger one
            return True # Return True indicating a merge happened
        return False # Return False indicating they were already merged

# --- 2. MAIN ALGORITHM ---
def segment_image(image_path, tau=15):
    print(f"\n--- Starting Segmentation on '{image_path}' (Tau={tau}) ---") # Print start message with file and tau

    # 1. Load Image
    # We load in Grayscale because Eq 5.2 uses simple intensity difference: |f(xi) - f(xj)|
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE) # Load the image in black and white mode
    if img is None: # Check if the image failed to lead
        print("Error: Image not found. Please check the path.") # Print error message
        return # Exit the function

    h, w = img.shape # Get the height and width of the image
    n_pixels = h * w # Calculate total number of pixels
    print(f"Image loaded: {w}x{h} pixels.") # Print image dimensions

    # 2. Build Graph (Edges)
    # We flatten the 2D grid to 1D: index = y * w + x
    print("Building graph edges...") # Inform user that graph building has started
    edges = [] # Initialize an empty list to store edges

    # Pre-flatten image for fast access
    flat_img = img.flatten().astype(np.int16) # Convert image to 1D array of integers to avoid overflow

    t0 = time.time() # Record start time for performance measurement
    # Iterate over every pixel to find neighbors (Eq 5.1)
    # We only need to look Forward (Right, Down, Down-Right) to create unique undirected edges
    for y in range(h): # Loop through each row
        for x in range(w): # Loop through each column
            u = y * w + x # Calculate unique 1D index for current pixel (x,y)

            # Neighbor 1: Right (x+1, y)
            if x < w - 1: # Check if not at the right edge
                v = y * w + (x + 1) # Calculate 1D index of the right neighbor
                diff = abs(flat_img[u] - flat_img[v]) # Calculate absolute intensity difference
                edges.append((diff, u, v)) # Add edge (weight, node1, node2) to list

            # Neighbor 2: Down (x, y+1)
            if y < h - 1: # Check if not at the bottom edge
                v = (y + 1) * w + x # Calculate 1D index of the neighbor below
                diff = abs(flat_img[u] - flat_img[v]) # Calculate absolute intensity difference
                edges.append((diff, u, v)) # Add edge to list

            # Neighbor 3: Diagonal Down-Right (x+1, y+1)
            if x < w - 1 and y < h - 1: # Check if not at right or bottom edge
                v = (y + 1) * w + (x + 1) # Calculate 1D index of diagonal neighbor
                diff = abs(flat_img[u] - flat_img[v]) # Calculate absolute intensity difference
                edges.append((diff, u, v)) # Add edge to list

    print(f"Graph constructed with {len(edges)} edges in {time.time()-t0:.2f}s.") # Print stats

    # 3. Sort Edges (Eq 5.5)
    print("Sorting edges by weight...") # Print status
    edges.sort(key=lambda x: x[0]) # Sort all edges by weight (difference) ascending
                        
    # 4. Merge Segments (The Core Logic - Eq 5.6)
    print("Merging segments...") # Print status
    dsu = DisjointSet(n_pixels) # Create DisjointSet to track segments for all pixels

    for weight, u, v in edges: # Iterate through sorted edges
        # The Simplified Threshold logic:
        # If weight is greater than Tau, we STOP merging (or just skip).
        # Since edges are sorted, we can actually 'break' if we want strictly <= Tau,
        # but iterating through is safer if logic changes.
        if weight > tau: # Check if edge weight exceeds threshold tau
            continue # Skip this edge if weight is too high

        # DSU.union automatically checks "if c(ni) != c(nj)" internally
        dsu.union(u, v) # Attempt to merge pixels u and v

    # 5. Reconstruct & Count
    print("Reconstructing segmented image...") # Print status

    # Create a random color for each segment root
    colors = {} # Dictionary to store color for each segment ID
    segment_counts = {} # Dictionary to count pixels in each segment
    output_img = np.zeros((h, w, 3), dtype=np.uint8) # Create empty color image for output

    for y in range(h): # Loop through rows
        for x in range(w): # Loop through columns
            idx = y * w + x # Get 1D index
            root = dsu.find(idx) # Find the segment ID (root) for this pixel

            if root not in colors: # If this segment has no color yet
                colors[root] = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)) # Generate random color
                segment_counts[root] = 0 # Initialize count for this segment

            output_img[y, x] = colors[root] # Color the pixel in output image
            segment_counts[root] += 1 # Increment pixel count for this segment

    # --- Print Statistics ---
    print(f"\nTotal Segments Found: {len(segment_counts)}") # Print total number of segments

    # Sort segments by size
    sorted_segs = sorted(segment_counts.items(), key=lambda item: item[1], reverse=True) # Sort by size descending
    print("Top 5 Largest Segments (Pixel Counts):") # Print header
    for i in range(min(5, len(sorted_segs))): # Loop through top 5
        seg_id, count = sorted_segs[i] # Get ID and size
        print(f"  Segment {seg_id}: {count} pixels ({count/n_pixels*100:.1f}%)") # Print details

    # Save and Show
    output_filename = f"segmented_tau{tau}.png" # Define output filename
    cv2.imwrite(output_filename, output_img) # Save the image to disk
    print(f"Result saved to {output_filename}") # Print save confirmation

    # Simple display
    plt.figure(figsize=(10, 5)) # Create a plot figure
    plt.subplot(1, 2, 1); plt.title("Original"); plt.imshow(img, cmap='gray'); plt.axis('off') # Show original image
    plt.subplot(1, 2, 2); plt.title(f"Segmented (Tau={tau})"); plt.imshow(cv2.cvtColor(output_img, cv2.COLOR_BGR2RGB)); plt.axis('off') # Show result
    plt.show() # Display the plot

if __name__ == "__main__":
    # Use the user provided license plate if available
    target_image = 'license_plate.jpg' # Default target image
    if not os.path.exists(target_image): # Check if default image exists
        if os.path.exists('test_image.jpg'): # Check for alternative image
            target_image = 'test_image.jpg' # Use alternative
        else: # If neither exists
            print("No image found to segment.") # Print error
            exit() # Stop program

    # Run for multiple Tau values to compare
    for t in [1, 3, 5, 10, 15, 20, 30, 50]: # List of tau values to test
        segment_image(target_image, tau=t) # Run segmentation for each tau
