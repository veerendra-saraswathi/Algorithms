#. bin python code. 
#  Conceptual Python code outline for FFD
#
def first_fit_decreasing(items, bin_capacity):
    # 1. Sort items in decreasing order (O(N log N))
    items.sort(reverse=True)
    
    # Initialize the list of bins, storing current free capacity
    bins = [] 

    # 2. Iterate through each item (O(N))
    for item_size in items:
        # 3. Try placing the item in the first bin it fits (O(M), where M is number of bins)
        placed = False
        for i in range(len(bins)):
            if bins[i] >= item_size:
                bins[i] -= item_size  # Reduce remaining capacity
                placed = True
                break
        
        # 4. If the item couldn't be placed, open a new bin
        if not placed:
            new_bin_capacity = bin_capacity - item_size
            bins.append(new_bin_capacity)

    return len(bins) # Return the total number of bins used
