"""No Redis needed: python tests/test_gpu_lease_renewal.py"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'LiteLLM'))
from gpu_admission import GPUAdmission, GPULease


class FlakyRedis:
    def __init__(self):
        self.fail = 0  # next N evals raise; -1 = fail forever

    async def eval(self, *args):
        if self.fail:
            self.fail -= self.fail > 0
            raise RuntimeError('boom')
        return 1


async def main():
    redis = FlakyRedis()
    gate = GPUAdmission(redis, lease_ttl=.6)  # renew every .2s, retry every .2s
    lease = GPULease(gate, 't')
    redis.fail = 2  # two failed renewals (~.4s) stay within the .6s TTL
    await asyncio.sleep(1.0)
    assert not lease.lost.is_set(), 'single failed renewal must not lose the lease'
    redis.fail = -1  # sustained outage
    await asyncio.wait_for(lease.lost.wait(), 1.5)
    redis.fail = 0
    await lease.release()
    print('lease renewal checks passed')


asyncio.run(main())
