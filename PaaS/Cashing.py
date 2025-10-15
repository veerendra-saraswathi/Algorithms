## LRU/LFU Caching: Accelerates SaaS queries; evicts least-used data. Python: Yes, collections.OrderedDict for LRU.
##That's a great choice for optimizing SaaS queries! LRU Caching is essential for managing memory and minimizing latency by keeping the most relevant data close at hand.

## I've created the Python program using collections.OrderedDict to efficiently implement the Least Recently Used (LRU) algorithm.

import collections

class LRUCache:
    """
    Implements the Least Recently Used (LRU) cache policy.
    
    Uses collections.OrderedDict, which maintains insertion order.
    Accessing a key (get) or inserting a key (put) moves it to the end (MRU position).
    When capacity is exceeded, the key at the beginning (LRU position) is evicted.
    """

    def __init__(self, capacity):
        # Cache capacity limit
        self.capacity = capacity
        # OrderedDict stores the key:value pairs. The order determines recency.
        self.cache = collections.OrderedDict()
        
    def get(self, key):
        """
        Retrieves the value for the key. If found, moves the key to the MRU position.
        
        Time complexity: O(1)
        """
        if key not in self.cache:
            return -1 # Standard way to signal a cache miss
        
        # 1. Retrieve the value
        value = self.cache[key]
        
        # 2. Move to MRU position (end of the OrderedDict)
        # Setting the key again with the retrieved value automatically moves it to the end.
        self.cache.move_to_end(key)
        
        return value

    def put(self, key, value):
        """
        Inserts or updates a key-value pair. Handles eviction if capacity is full.
        
        Time complexity: O(1)
        """
        if key in self.cache:
            # Update existing key: move it to the MRU position
            self.cache[key] = value
            self.cache.move_to_end(key)
        else:
            # Insert new key
            self.cache[key] = value
            
            # Check capacity and evict if necessary
            if len(self.cache) > self.capacity:
                # Evict the first item (the LRU item)
                # last=False means pop the first item (FIFO order, which is the LRU in this context)
                lru_key, _ = self.cache.popitem(last=False)
                print(f"  [EVICTION] Evicted LRU key: {lru_key}")

    def display(self):
        """Displays the current state of the cache (LRU to MRU)."""
        print(f"Cache State (Capacity: {self.capacity}, Size: {len(self.cache)}):")
        # List items from LRU (front) to MRU (back)
        items = list(self.cache.items())
        display_str = " -> ".join([f"{k}:{v}" for k, v in items])
        print(f"  LRU -> {display_str} <- MRU")


# --- Simulation Example ---

if __name__ == "__main__":
    
    # Initialize cache with a capacity of 3
    cache_capacity = 3
    lru = LRUCache(cache_capacity)

    print("--- LRU Caching Simulation Started ---")
    
    # 1. Populate the cache (A, B, C)
    print("\n1. Initial Population:")
    lru.put('A', 10)
    lru.put('B', 20)
    lru.put('C', 30)
    lru.display() # Expected: A -> B -> C

    # 2. Access 'A' (A is now MRU)
    print("\n2. Accessing 'A' (Cache Hit):")
    val_a = lru.get('A')
    print(f"  Retrieved A: {val_a}")
    lru.display() # Expected: B -> C -> A (B is now LRU)

    # 3. Add a new item 'D' (triggers eviction of LRU item 'B')
    print("\n3. Inserting 'D' (Triggers Eviction):")
    lru.put('D', 40)
    lru.display() # Expected: C -> A -> D (C is now LRU)

    # 4. Access 'C' (C is now MRU)
    print("\n4. Accessing 'C' (Cache Hit):")
    val_c = lru.get('C')
    print(f"  Retrieved C: {val_c}")
    lru.display() # Expected: A -> D -> C (A is now LRU)

    # 5. Add a new item 'E' (triggers eviction of LRU item 'A')
    print("\n5. Inserting 'E' (Triggers Eviction):")
    lru.put('E', 50)
    lru.display() # Expected: D -> C -> E

    # 6. Try to get the evicted item 'B' (Cache Miss)
    print("\n6. Accessing 'B' (Cache Miss):")
    val_b = lru.get('B')
    print(f"  Retrieved B: {val_b}") # Expected: -1
    lru.display() # Order should remain D -> C -> E (no change)

## This file contains the LRUCache class, which handles the core logic of accessing (moving to MRU) and inserting/evicting (popping the LRU item from the front).

##Let me know if you'd like to extend this to include LFU (Least Frequently Used) caching as well, or if you want to explore the performance differences between LRU and LFU!
