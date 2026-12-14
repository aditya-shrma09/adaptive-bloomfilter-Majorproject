
import math
import hashlib


class BloomFilter:

    def __init__(self, expected_items, false_positive_rate=0.01):

        if expected_items <= 0:
            raise ValueError("expected_items must be positive")

        if not 0 < false_positive_rate < 1:
            raise ValueError("false_positive_rate must be between 0 and 1")

        self.n = expected_items
        self.p = false_positive_rate

        # Calculate optimal bit array size (m)
        self.m = math.ceil(
            -(self.n * math.log(self.p)) / (math.log(2) ** 2)
        )

        # Calculate optimal number of hash functions (k)
        self.k = max(
            1,
            round((self.m / self.n) * math.log(2))
        )

        # Allocate bit array
        self.bit_array = bytearray((self.m + 7) // 8)

        self.inserted_items = 0

    
    def _hash_positions(self, item):

        item = str(item).encode("utf-8")

        digest = hashlib.blake2b(item, digest_size=16).digest()

        h1 = int.from_bytes(digest[:8], byteorder="big")
        h2 = int.from_bytes(digest[8:], byteorder="big")

        h1 %= self.m
        h2 %= self.m

    # Ensure the step size is relatively prime to m
        if h2 == 0:
            h2 = 1

        while math.gcd(h2, self.m) != 1:
            h2 = (h2 + 1) % self.m
            if h2 == 0:
                h2 = 1

        for i in range(self.k):
            yield (h1 + i * h2) % self.m


    def add(self, item):

        for position in self._hash_positions(item):

            byte_index = position // 8
            bit_index = position % 8

            self.bit_array[byte_index] |= (1 << bit_index)

        self.inserted_items += 1

    def check(self, item):

        for position in self._hash_positions(item):

            byte_index = position // 8
            bit_index = position % 8

            if not (self.bit_array[byte_index] & (1 << bit_index)):
                return False

        return True

    def get_memory_usage(self):

        return len(self.bit_array)

    def get_bit_occupancy(self):

        bits_set = sum(byte.bit_count() for byte in self.bit_array)

        return (bits_set / self.m) * 100

    def get_estimated_fpr(self):

        occupancy = self.get_bit_occupancy() / 100

        return occupancy ** self.k

    def display_info(self):

        print("\n" + "=" * 40)
        print("       BLOOM FILTER INFORMATION")
        print("=" * 40)

        print(f"Expected capacity (n) : {self.n:,}")
        print(f"Target FPR (p)        : {self.p * 100:.2f}%")
        print(f"Bit array size (m)    : {self.m:,} bits")
        print(f"Hash functions (k)    : {self.k}")
        print(f"Inserted items        : {self.inserted_items:,}")
        print(f"Memory usage          : {self.get_memory_usage():,} bytes")
        print(f"Bit occupancy         : {self.get_bit_occupancy():.2f}%")
        print(f"Estimated FPR         : {self.get_estimated_fpr() * 100:.4f}%")

        print("=" * 40)


if __name__ == "__main__":

    # Small standalone test
    bf = BloomFilter(
        expected_items=100000,
        false_positive_rate=0.01
    )

    test_visitors = [101, 102, 103, 104, 105]

    for visitor in test_visitors:
        bf.add(visitor)

    print("Testing inserted visitors:")

    for visitor in test_visitors:
        print(visitor, "->", bf.check(visitor))

    print("\nTesting an unseen visitor:")
    print(999999, "->", bf.check(999999))

    bf.display_info()
