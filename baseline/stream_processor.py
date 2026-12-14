
import time

from src.stream_generator import generate_stream
from baseline.bloomfilter import BloomFilter


class StreamProcessor:

    def __init__(self, expected_items=100000, false_positive_rate=0.01):

        self.bloom_filter = BloomFilter(
            expected_items=expected_items,
            false_positive_rate=false_positive_rate
        )

        self.seen_visitors = set()

        self.total_events = 0
        self.new_visitors = 0
        self.possibly_existing = 0
        self.false_positives = 0
        self.invalid_events = 0

        self.report_every = 10000

    def process_event(self, event):

        if not isinstance(event, dict) or event.get("visitorid") is None:
            self.invalid_events += 1
            return

        try:
            visitor_id = int(event["visitorid"])
        except (ValueError, TypeError):
            self.invalid_events += 1
            return

        self.total_events += 1

        actually_seen = visitor_id in self.seen_visitors
        possibly_present = self.bloom_filter.check(visitor_id)

        if possibly_present:

            self.possibly_existing += 1

            if not actually_seen:
                self.false_positives += 1

        else:

            self.new_visitors += 1
            self.bloom_filter.add(visitor_id)

        self.seen_visitors.add(visitor_id)

        if self.total_events % self.report_every == 0:
            print(
                f"Processed: {self.total_events:,} | "
                f"Unique: {len(self.seen_visitors):,} | "
                f"BF positive: {self.possibly_existing:,} | "
                f"False positives: {self.false_positives:,}"
            )

    def process_stream(self, stream):

        print("\nStarting conventional Bloom Filter processing...\n")

        start_time = time.perf_counter()

        for event in stream:
            self.process_event(event)

        elapsed_time = time.perf_counter() - start_time

        self.display_summary(elapsed_time)

    def display_summary(self, elapsed_time):

        actual_new_queries = self.new_visitors + self.false_positives

        actual_fpr = (
            self.false_positives / actual_new_queries
            if actual_new_queries > 0 else 0
        )

        throughput = (
            self.total_events / elapsed_time
            if elapsed_time > 0 else 0
        )

        print("\n" + "=" * 50)
        print("       CONVENTIONAL BLOOM FILTER RESULTS")
        print("=" * 50)

        print(f"Total events processed : {self.total_events:,}")
        print(f"Actual unique visitors : {len(self.seen_visitors):,}")
        print(f"BF positive queries    : {self.possibly_existing:,}")
        print(f"BF negative queries    : {self.new_visitors:,}")
        print(f"False positives        : {self.false_positives:,}")
        print(f"Invalid events         : {self.invalid_events:,}")

        print(f"\nActual FPR             : {actual_fpr * 100:.4f}%")
        print(f"Processing time        : {elapsed_time:.4f} seconds")
        print(f"Throughput             : {throughput:.2f} events/sec")

        self.bloom_filter.display_info()

        print("=" * 50)


if __name__ == "__main__":

    processor = StreamProcessor(
        expected_items=100000,
        false_positive_rate=0.01
    )

    stream = generate_stream(
        delay=0,
        limit=300000
    )

    processor.process_stream(stream)
    # Test FPR using 100,000 guaranteed-unseen test items
test_count = 100000

false_positive_count = sum(
    processor.bloom_filter.check(f"unseen_test_{i}")
    for i in range(test_count)
)

test_fpr = false_positive_count / test_count

print("\nINDEPENDENT FPR TEST")
print("------------------------------")
print(f"Test items: {test_count:,}")
print(f"False positives: {false_positive_count:,}")
print(f"Measured FPR: {test_fpr * 100:.4f}%")


