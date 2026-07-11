"""
sanity_check.py

Runs all major integration tests for the
Quantum-Safe AI Steganography project.

This script should be executed before
starting any training session.

Usage
-----

py sanity_check.py
"""

import traceback


# -----------------------------------------------------
# Helper
# -----------------------------------------------------

def run_test(name, function):

    print()

    print("=" * 70)

    print(name)

    print("=" * 70)

    try:

        function()

        print()

        print(f"[PASS] {name}")

        return True

    except Exception:

        print()

        print(f"[FAIL] {name}")

        traceback.print_exc()

        return False
    
# -----------------------------------------------------
# Import Tests
# -----------------------------------------------------

from test_crypto_pipeline import main as crypto_test

from test_payload_formatter import main as payload_formatter_test

from test_payload_encoder import main as payload_encoder_test

from test_encoder import main as encoder_test

from test_decoder import main as decoder_test

from test_stego_model import main as stego_model_test

from test_full_pipeline import main as full_pipeline_test

# -----------------------------------------------------
# Main
# -----------------------------------------------------

def main():

    print()

    print("=" * 70)

    print("QUANTUM-SAFE STEGANOGRAPHY SANITY CHECK")

    print("=" * 70)

    results = []

    results.append(

        run_test(

            "Crypto",

            crypto_test

        )

    )

    results.append(

        run_test(

            "Payload Formatter",

            payload_formatter_test

        )

    )

    results.append(

        run_test(

            "Payload Encoder",

            payload_encoder_test

        )

    )

    results.append(

        run_test(

            "Encoder",

            encoder_test

        )

    )

    results.append(

        run_test(

            "Decoder",

            decoder_test

        )

    )

    results.append(

        run_test(

            "Stego Model",

            stego_model_test

        )

    )

    results.append(

        run_test(

            "Full Pipeline",

            full_pipeline_test

        )

    )

    print()

    print("=" * 70)

    print("SUMMARY")

    print("=" * 70)

    passed = sum(results)

    total = len(results)

    print()

    print(f"Passed : {passed}/{total}")

    if passed == total:

        print()

        print("ALL TESTS PASSED")

        print("Project is ready for training.")

    else:

        print()

        print(

            f"{total-passed} test(s) failed."

        )

        print(

            "Resolve failures before training."

        )

    print()

    print("=" * 70)


if __name__ == "__main__":

    main()