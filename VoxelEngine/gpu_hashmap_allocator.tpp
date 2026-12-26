#ifndef GPU_HASHMAP_ALLOCATOR_TPP
#define GPU_HASHMAP_ALLOCATOR_TPP

#include "gpu_hashmap_allocator.h"

template<LockFreeKey K, LockFreeValue V, ThreadMode Mode>
GPUHashMap<K, V, Mode>::GPUHashMap()
	: m_Table(true)
{
}

template<LockFreeKey K, LockFreeValue V, ThreadMode Mode>
bool GPUHashMap<K, V, Mode>::Create(size_t cap)
{
    size_t actualCap = NextPowerOfTwo(cap);

    if (!m_Table.Create(GL_SHADER_STORAGE_BUFFER, actualCap, BufferAccess::ReadWrite))
        return false;

    Entry* table = m_Table.GetContents();

    for (size_t i = 0; i < actualCap; ++i)
    {
        table[i].key = EMPTY_KEY;
    }

    return true;
}

template<LockFreeKey K, LockFreeValue V, ThreadMode Mode>
void GPUHashMap<K, V, Mode>::Destroy()
{
    m_Table.Destroy();
}

template<LockFreeKey K, LockFreeValue V, ThreadMode Mode>
bool GPUHashMap<K, V, Mode>::Insert(const K& key, const V& value)
{
    while (true)
    {
        Entry* e = _FindSlot(key);
        if (!e) return false;
        std::atomic_ref<K> slot(e->key);
        K current = slot.load(std::memory_order_acquire);
        if (current != key && current != EMPTY_KEY && current != TOMBSTONE_KEY) continue;
        if (!slot.compare_exchange_strong(current, RESERVED_KEY, std::memory_order_acq_rel)) continue;
        e->value = value;
        slot.store(key, std::memory_order_release);
        return true;
    }
}

template<LockFreeKey K, LockFreeValue V, ThreadMode Mode>
bool GPUHashMap<K, V, Mode>::Find(const K& key, V& out) const
{
    const Entry* table = m_Table.GetContents();
    assert(table != nullptr);
    assert(key != TOMBSTONE_KEY && key != EMPTY_KEY);


    size_t cap = m_Table.GetSize();

    uint32_t start = _Hash(key);

    for (size_t probe = 0; probe < cap; ++probe)
    {
        const Entry& entry = table[(start + probe) % cap];

        std::atomic_ref<const K> atomicKey(entry.key);

        K current = atomicKey.load(std::memory_order_acquire);

        if (current == EMPTY_KEY)
            return false;

        if (current == key)
        {
            out = entry.value;
            return true;
        }
    }

    return false;
}

template<LockFreeKey K, LockFreeValue V, ThreadMode Mode>
bool GPUHashMap<K, V, Mode>::Contains(const K& key) const
{
    V tmp;
    return Find(key, tmp);
}

template<LockFreeKey K, LockFreeValue V, ThreadMode Mode>
bool GPUHashMap<K, V, Mode>::Erase(const K& key)
{
    assert(m_Table.GetContents() != nullptr);
    assert(key != EMPTY_KEY && key != TOMBSTONE_KEY && key != RESERVED_KEY);

    V discarded;
    return _Take(key, discarded);    // only one concurrent caller gets true
}

template<LockFreeKey K, LockFreeValue V, ThreadMode Mode>
void GPUHashMap<K, V, Mode>::BindBuffer(GLuint location)
{
    m_Table.BindBufferBase(location);
}

template<LockFreeKey K, LockFreeValue V, ThreadMode Mode>
template<typename... Args>
bool GPUHashMap<K, V, Mode>::Emplace(const K& key, Args&&... args)
{
    assert(m_Table.GetContents() != nullptr);
    assert(key != EMPTY_KEY && key != TOMBSTONE_KEY && key != RESERVED_KEY);

    // build once, outside the loop, so a retry never forwards moved-from arguments
    V value(std::forward<Args>(args)...);

    while (true)
    {
        // the key's own slot if present, else the first free one
        Entry* entry = _FindSlot(key);
        if (!entry)
            return false; // table full

        std::atomic_ref<K> slot(entry->key);
        K current = slot.load(std::memory_order_acquire);

        if (current != key && current != EMPTY_KEY && current != TOMBSTONE_KEY)
            continue; // another thread took the slot, probe again

        // reserve the slot so no one reads a half-written value
        if (!slot.compare_exchange_strong(current, RESERVED_KEY, std::memory_order_acq_rel))
            continue;

        entry->value = value;
        slot.store(key, std::memory_order_release); // publish
        return true;
    }
}
template<LockFreeKey K, LockFreeValue V, ThreadMode Mode>
typename GPUHashMap<K, V, Mode>::Entry*
GPUHashMap<K, V, Mode>::_FindSlot(const K& key)
{
    Entry* table = m_Table.GetContents();
    const size_t cap = m_Table.GetSize();
    const uint32_t start = _Hash(key);
    Entry* reusable = nullptr;
    for (size_t probe = 0; probe < cap; ++probe)
    {
        Entry& e = table[(start + probe) % cap];
        const K current = std::atomic_ref<K>(e.key).load(std::memory_order_acquire);
        if (current == key) return &e;
        if (current == EMPTY_KEY) return reusable ? reusable : &e;
        if (current == TOMBSTONE_KEY && !reusable) reusable = &e;
    }
    return reusable;
}

template<LockFreeKey K, LockFreeValue V, ThreadMode Mode>
bool GPUHashMap<K, V, Mode>::_Take(const K& key, V& out)
{
    Entry* e = _FindSlot(key);
    if (!e) return false;
    std::atomic_ref<K> slot(e->key);
    K expected = key;
    if (!slot.compare_exchange_strong(expected, RESERVED_KEY, std::memory_order_acq_rel))
        return false;
    out = e->value;
    slot.store(TOMBSTONE_KEY, std::memory_order_release);
    return true;
}

#endif