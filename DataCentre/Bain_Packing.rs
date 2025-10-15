const BIN_CAPACITY: u32 = 10;
let item_sizes: Vec<u32> = vec![5, 5, 3, 2, 1]; // Already sorted
let mut bins: Vec<u32> = Vec::new(); // Store remaining capacity of the bins

for item_size in item_sizes {
    let mut placed = false;
    
    // 1. Try to fit the item into an existing bin
    for bin_remaining_capacity in &mut bins {
        // Rust uses &mut to allow modification of the value inside the vector
        if *bin_remaining_capacity >= item_size {
            *bin_remaining_capacity -= item_size; // Decrease remaining capacity
            placed = true;
            break; // Found a fit, move to the next item
        }
    }
    
    // 2. If it couldn't fit anywhere, create a new bin
    if !placed {
        let new_bin_capacity = BIN_CAPACITY - item_size;
        bins.push(new_bin_capacity);
    }
}

// The number of bins used is simply bins.len()

const BIN_CAPACITY: u32 = 10;
let item_sizes: Vec<u32> = vec![5, 5, 3, 2, 1]; // Already sorted
let mut bins: Vec<u32> = Vec::new(); // Store remaining capacity of the bins

for item_size in item_sizes {
    let mut placed = false;
    
    // 1. Try to fit the item into an existing bin
    for bin_remaining_capacity in &mut bins {
        // Rust uses &mut to allow modification of the value inside the vector
        if *bin_remaining_capacity >= item_size {
            *bin_remaining_capacity -= item_size; // Decrease remaining capacity
            placed = true;
            break; // Found a fit, move to the next item
        }
    }
    
    // 2. If it couldn't fit anywhere, create a new bin
    if !placed {
        let new_bin_capacity = BIN_CAPACITY - item_size;
        bins.push(new_bin_capacity);
    }
}

// The number of bins used is simply bins.len()

// This is where you iterate over the sorted items and then iterate over the bins to find the first fit.

const BIN_CAPACITY: u32 = 10;
let item_sizes: Vec<u32> = vec![5, 5, 3, 2, 1]; // Already sorted
let mut bins: Vec<u32> = Vec::new(); // Store remaining capacity of the bins

for item_size in item_sizes {
    let mut placed = false;
    
    // 1. Try to fit the item into an existing bin
    for bin_remaining_capacity in &mut bins {
        // Rust uses &mut to allow modification of the value inside the vector
        if *bin_remaining_capacity >= item_size {
            *bin_remaining_capacity -= item_size; // Decrease remaining capacity
            placed = true;
            break; // Found a fit, move to the next item
        }
    }
    
    // 2. If it couldn't fit anywhere, create a new bin
    if !placed {
        let new_bin_capacity = BIN_CAPACITY - item_size;
        bins.push(new_bin_capacity);
    }
}

// The number of bins used is simply bins.len()
// ey Rust Features Used
//Vec<T>: The standard, growable array type.

//Mutability (mut): Variables that change must be declared with mut.

//Borrowing (&mut): The loop over bins uses a mutable reference (&mut bins). This is critical in Rust; it allows the capacity of the existing bins to be modified without taking ownership of the entire bins vector.

//Dereferencing (*): Inside the inner loop, *bin_remaining_capacity is used to access and modify the actual integer value that the mutable reference points to.

//The implementation is very similar in structure to Python's, but the explicit handling of mutability and references (&mut, *) is essential for writing correct and safe Rust code. The final Rust solution would also be around 50 lines of concise code, plus boilerplate for a main function and error handling if necessary.







