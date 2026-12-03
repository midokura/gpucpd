# P1 kernel patch — `/dev/nvidia-uvm-gmemctl` control device

> **Status:** IMPLEMENTED on `pvnis/open-gpu-kernel-modules` branch
> `feat/gmem-gmemctl-device` (canonical). Built clean on fury (0 errors/warnings).
> Folded in review fixes: READ is lookup-only (`NV_ERR_OBJECT_NOT_FOUND`, no registry
> growth), LIST clamps its allocation to 64Ki ids, and `_Static_assert` pins the
> 72/80/48 param sizes. The code blocks below are the original design; the branch is
> the source of truth.

Implements the node-level gmem control (ADR-0001 P1, `P1-gmem-control-abi.md`) as a
**separate char device** in `nvidia-uvm`, reusing the existing gmem group registry
(`g_gmem_groups` / `gmem_group_lookup` / `gmem_read_nonneg` in `uvm_va_space.c`). It
adds no code to the existing `uvm_ioctl` / `STACK_INIT_CHECK` path, so it cannot
affect the UVM fast path under soak. `CAP_SYS_ADMIN`-gated on open; the daemon
(root) is the only opener; a sandbox never reaches it.

**To build/load (gvisor-fury, on the T400):** apply to the `feat/gmem-swapped`
nvidia-uvm tree (the one carrying the gmem groups + swapped counter), `make
modules`, reload, then create the node:
```
major=$(awk '$2=="nvidia-uvm-gmemctl"{print $1}' /proc/devices)   # printk also logs it
sudo mknod /dev/nvidia-uvm-gmemctl c "$major" 0 && sudo chmod 600 /dev/nvidia-uvm-gmemctl
```
The ABI numbers/sizes here must match the Rust `DevGmemctl` (swap.rs): magic `0xB7`,
nr 1/2/3, `_IOWR`, params 72/80/48 bytes.

---

## 1. Header `uvm_gmemctl.h` (new file)

```c
#ifndef __UVM_GMEMCTL_H__
#define __UVM_GMEMCTL_H__
#include "uvm_linux.h"          // NvU32/NvU64, NV_STATUS, NV_ALIGN_BYTES
#include <linux/ioctl.h>

#define UVM_GMEMCTL_MAGIC 0xB7

typedef struct {
    NvU32     abiVersion;              // IN  = 1
    NvU32     pad0;
    NvU64     groupId     NV_ALIGN_BYTES(8); // IN
    NvU64     limit       NV_ALIGN_BYTES(8); // IN  0 = uncapped
    NvU64     floor       NV_ALIGN_BYTES(8); // IN
    NvU64     reserved[4] NV_ALIGN_BYTES(8); // IN  must be 0
    NV_STATUS rmStatus;                // OUT
    NvU32     pad1;
} UVM_GMEMCTL_SET_GROUP_LIMIT_PARAMS;   // 72 bytes

typedef struct {
    NvU32     abiVersion;              // IN
    NvU32     pad0;
    NvU64     groupId     NV_ALIGN_BYTES(8); // IN
    NvU64     limit       NV_ALIGN_BYTES(8); // OUT
    NvU64     floor       NV_ALIGN_BYTES(8); // OUT
    NvU64     resident    NV_ALIGN_BYTES(8); // OUT
    NvU64     evicted     NV_ALIGN_BYTES(8); // OUT
    NvU64     swapped     NV_ALIGN_BYTES(8); // OUT
    NvU64     reserved[2] NV_ALIGN_BYTES(8);
    NV_STATUS rmStatus;                // OUT
    NvU32     pad1;
} UVM_GMEMCTL_READ_GROUP_PARAMS;        // 80 bytes

typedef struct {
    NvU32     abiVersion;              // IN
    NvU32     max;                     // IN  capacity of ids[]
    NvU32     count;                   // OUT groups present (may exceed max)
    NvU32     pad0;
    NvU64     idsUserPtr  NV_ALIGN_BYTES(8); // IN  __user NvU64[max]
    NvU64     reserved[2] NV_ALIGN_BYTES(8);
    NV_STATUS rmStatus;                // OUT
    NvU32     pad1;
} UVM_GMEMCTL_LIST_GROUPS_PARAMS;       // 48 bytes

#define UVM_GMEMCTL_SET_GROUP_LIMIT _IOWR(UVM_GMEMCTL_MAGIC, 1, UVM_GMEMCTL_SET_GROUP_LIMIT_PARAMS)
#define UVM_GMEMCTL_READ_GROUP      _IOWR(UVM_GMEMCTL_MAGIC, 2, UVM_GMEMCTL_READ_GROUP_PARAMS)
#define UVM_GMEMCTL_LIST_GROUPS     _IOWR(UVM_GMEMCTL_MAGIC, 3, UVM_GMEMCTL_LIST_GROUPS_PARAMS)
#endif
```

## 2. `uvm_va_space.c` — control helpers (add after the gmem group registry, ~line 2250)

These operate on the registry by id, with **no va_space** (unlike `do_set_gmem_limit`,
which enrolls one). `uvm_gmem_ctl_set` get-or-creates (so the daemon may cap a group
before the sandbox enrolls into the same id); `uvm_gmem_ctl_read` likewise (an unknown
id reads back zeros — harmless; the daemon reads ids it learned from Hello/LIST).

```c
NV_STATUS uvm_gmem_ctl_set(NvU64 id, NvU64 limit, NvU64 floor)
{
    gmem_group_t *g;
    if (limit != 0 && floor > limit)
        return NV_ERR_INVALID_ARGUMENT;
    g = gmem_group_lookup(id);
    if (!g)
        return NV_ERR_NO_MEMORY;
    atomic64_set(&g->limit, (long long)limit);
    atomic64_set(&g->floor, (long long)floor);
    return NV_OK;
}

NV_STATUS uvm_gmem_ctl_read(NvU64 id, NvU64 *limit, NvU64 *floor,
                            NvU64 *resident, NvU64 *evicted, NvU64 *swapped)
{
    gmem_group_t *g = gmem_group_lookup(id);
    if (!g)
        return NV_ERR_NO_MEMORY;
    *limit    = (NvU64)atomic64_read(&g->limit);
    *floor    = (NvU64)atomic64_read(&g->floor);
    *resident = gmem_read_nonneg(&g->resident);
    *evicted  = (NvU64)atomic64_read(&g->evicted);
    *swapped  = gmem_read_nonneg(&g->swapped);
    return NV_OK;
}

// Fills up to max ids into the kernel buffer out_ids; *out_count is the true total
// (caller retries with a bigger buffer if it exceeds max).
NV_STATUS uvm_gmem_ctl_list(NvU64 *out_ids, NvU32 max, NvU32 *out_count)
{
    gmem_group_t *g;
    NvU32 n = 0;
    mutex_lock(&g_gmem_groups_lock);
    list_for_each_entry(g, &g_gmem_groups, list) {
        if (n < max)
            out_ids[n] = g->id;
        n++;
    }
    mutex_unlock(&g_gmem_groups_lock);
    *out_count = n;
    return NV_OK;
}
```
Declare in `uvm_va_space.h`:
```c
NV_STATUS uvm_gmem_ctl_set(NvU64 id, NvU64 limit, NvU64 floor);
NV_STATUS uvm_gmem_ctl_read(NvU64 id, NvU64 *limit, NvU64 *floor,
                            NvU64 *resident, NvU64 *evicted, NvU64 *swapped);
NV_STATUS uvm_gmem_ctl_list(NvU64 *out_ids, NvU32 max, NvU32 *out_count);
```

## 3. `uvm.c` — the control device (self-contained; mirrors `uvm_chardev_create`)

```c
#include "uvm_gmemctl.h"

static dev_t      g_gmemctl_dev;
static struct cdev g_gmemctl_cdev;

static int uvm_gmemctl_open(struct inode *inode, struct file *filp)
{
    // Root/daemon only: the isolation boundary. A sandbox lacks CAP_SYS_ADMIN
    // in the init userns and can never open this device.
    if (!capable(CAP_SYS_ADMIN))
        return -EPERM;
    return 0;
}

static long uvm_gmemctl_ioctl(struct file *filp, unsigned int cmd, unsigned long arg)
{
    void __user *uarg = (void __user *)arg;
    switch (cmd) {
    case UVM_GMEMCTL_SET_GROUP_LIMIT: {
        UVM_GMEMCTL_SET_GROUP_LIMIT_PARAMS p;
        if (copy_from_user(&p, uarg, sizeof(p)))
            return -EFAULT;
        p.rmStatus = uvm_gmem_ctl_set(p.groupId, p.limit, p.floor);
        if (copy_to_user(uarg, &p, sizeof(p)))
            return -EFAULT;
        return 0;
    }
    case UVM_GMEMCTL_READ_GROUP: {
        UVM_GMEMCTL_READ_GROUP_PARAMS p;
        if (copy_from_user(&p, uarg, sizeof(p)))
            return -EFAULT;
        p.rmStatus = uvm_gmem_ctl_read(p.groupId, &p.limit, &p.floor,
                                       &p.resident, &p.evicted, &p.swapped);
        if (copy_to_user(uarg, &p, sizeof(p)))
            return -EFAULT;
        return 0;
    }
    case UVM_GMEMCTL_LIST_GROUPS: {
        UVM_GMEMCTL_LIST_GROUPS_PARAMS p;
        NvU64 *ids = NULL;
        NvU32 count = 0;
        if (copy_from_user(&p, uarg, sizeof(p)))
            return -EFAULT;
        if (p.max) {
            ids = uvm_kvmalloc((size_t)p.max * sizeof(NvU64));
            if (!ids)
                return -ENOMEM;
        }
        p.rmStatus = uvm_gmem_ctl_list(ids, p.max, &count);
        if (ids && p.idsUserPtr && count &&
            copy_to_user((void __user *)p.idsUserPtr, ids,
                         (size_t)min(count, p.max) * sizeof(NvU64))) {
            uvm_kvfree(ids);
            return -EFAULT;
        }
        uvm_kvfree(ids);
        p.count = count;
        if (copy_to_user(uarg, &p, sizeof(p)))
            return -EFAULT;
        return 0;
    }
    default:
        return -ENOTTY;
    }
}

static const struct file_operations uvm_gmemctl_fops = {
    .owner          = THIS_MODULE,
    .open           = uvm_gmemctl_open,
    .unlocked_ioctl = uvm_gmemctl_ioctl,
#if NVCPU_IS_X86_64
    .compat_ioctl   = uvm_gmemctl_ioctl,
#endif
};

static int uvm_gmemctl_create(void)
{
    int ret = alloc_chrdev_region(&g_gmemctl_dev, 0, 1, "nvidia-uvm-gmemctl");
    if (ret != 0)
        return ret;
    cdev_init(&g_gmemctl_cdev, &uvm_gmemctl_fops);
    g_gmemctl_cdev.owner = THIS_MODULE;
    ret = cdev_add(&g_gmemctl_cdev, g_gmemctl_dev, 1);
    if (ret != 0) {
        unregister_chrdev_region(g_gmemctl_dev, 1);
        return ret;
    }
    UVM_INFO_PRINT("nvidia-uvm-gmemctl: major %u (mknod c %u 0, root 0600)\n",
                   MAJOR(g_gmemctl_dev), MAJOR(g_gmemctl_dev));
    return 0;
}

static void uvm_gmemctl_exit(void)
{
    cdev_del(&g_gmemctl_cdev);
    unregister_chrdev_region(g_gmemctl_dev, 1);
}
```
Wire into `uvm_init()` (after `uvm_chardev_create()` succeeds) and `uvm_exit()`
(before `uvm_chardev_exit()`), with the matching error unwind:
```c
    ret = uvm_gmemctl_create();
    if (ret != 0) { UVM_ERR_PRINT("uvm_gmemctl_create failed: %d\n", ret); goto <cleanup>; }
...
    uvm_gmemctl_exit();
```
If `uvm_init_character_device`/`cdev_add` wrappers differ from raw `cdev_*`, mirror
whatever `uvm_chardev_create` uses — adapt to the tree.

## 4. Validate on fury (with the daemon)
1. Build + load the module; `mknod` the device (above), `chmod 600`.
2. Run `gpucpd` pointed at a real `DevGmemctl` (swap the FakeGmem for `DevGmemctl::open("/dev/nvidia-uvm-gmemctl")` — a one-line wiring in main behind a flag).
3. Start a capped gVisor CUDA sandbox (it enrolls group `fnv1a64(containerID)` via the normal #83 path). From the daemon: `list_groups` shows that id; `read_group` shows its resident/swapped; `set_group_limit(id, N, 0)` lowers the cap and the kernel evictor drains it — verify with the same kprobe used in the deploy soak.
4. Confirm a non-root / in-sandbox open of the device fails `-EPERM`.

## Notes / follow-ups
- `uvm_gmem_ctl_read` get-or-creating an empty group for an unknown id is benign but
  pollutes the registry if called with arbitrary ids; a non-creating lookup variant is
  a cheap hardening.
- The device node is created manually here; production would have nvidia-modprobe /
  udev create it with root-only perms.
