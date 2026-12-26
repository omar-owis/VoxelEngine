#ifndef GPU_CACHE_POLICY_H
#define GPU_CACHE_POLICY_H

#include "gpu_buffer_allocator.h"
#include "voxel_math.h"

#include <concepts>

template<typename Policy, typename ObjectID>
concept EvictionPolicy = requires(Policy policy, const ObjectID & objectID, int cap, GLint bindLocation)
{
    typename Policy::Handle;

    { Policy(cap) } -> std::same_as<Policy>;

    { policy.Create() } -> std::same_as<bool>;
    { policy.OnAccess(std::declval<typename Policy::Handle&>()) } noexcept -> std::same_as<void>;
    { policy.OnInsert(objectID) } noexcept -> std::same_as<typename Policy::Handle>;
    { policy.OnRemove(std::declval<typename Policy::Handle&>()) } noexcept -> std::same_as<void>;
    { policy.SelectVictim() } noexcept -> std::convertible_to<ObjectID>;

    { policy.BindBuffers(bindLocation) } -> std::same_as<void>;
};

template<typename ObjectID>
class LRUPolicy
{
public:
    using Index = uint32_t;
    static constexpr Index NULL_INDEX = std::numeric_limits<Index>::max();

    struct Handle 
    {
        Index index = NULL_INDEX;
    };

public:
    explicit LRUPolicy(int cap)
        : m_FreeList(cap)
        , m_Nodes(cap)
    {}

    // no gpu allocations, thus returns true without executing any code
    bool Create()
    {
        return true;
    }

    void OnAccess(Handle& h) noexcept
    {
        assert(_IsValid(h.index));
        _MoveToFront(h.index);
    }

    Handle OnInsert(const ObjectID& id) noexcept
    {
        Index idx = _AllocateNode();
        Node& n = m_Nodes[idx];

        n.id = id;
        n.prev = NULL_INDEX;
        n.next = NULL_INDEX;

        _InsertFront(idx);

        return Handle{ idx };
    }

    void OnRemove(Handle& h) noexcept
    {
        if (!_IsValid(h.index))
            return;

        _RemoveNode(h.index);
        _FreeNode(h.index);

        h.index = NULL_INDEX;
    }

    [[nodiscard]] ObjectID SelectVictim() noexcept
    {
        assert(m_Tail != NULL_INDEX);
        return m_Nodes[m_Tail].id;
    }

    void BindBuffers(GLint bufferLocation)
    {
        LOG_WARN(EngineSystem::GPU_BUFFER, "LRUPolicy does not have gpu bindings");
    }

private:
    struct Node 
    {
        ObjectID id;
        Index prev = NULL_INDEX;
        Index next = NULL_INDEX;
    };

private:
    std::vector<Node> m_Nodes;
    std::vector<Index> m_FreeList;

    Index m_Head = NULL_INDEX;
    Index m_Tail = NULL_INDEX;

private:
    bool _IsValid(Index i) const noexcept
    {
        return i != NULL_INDEX && i < m_Nodes.size();
    }

    Index _AllocateNode() noexcept
    {
        if (!m_FreeList.empty())
        {
            Index idx = m_FreeList.back();
            m_FreeList.pop_back();
            return idx;
        }

        m_Nodes.emplace_back();
        return static_cast<Index>(m_Nodes.size() - 1);
    }

    void _FreeNode(Index idx) noexcept
    {
        m_FreeList.push_back(idx);
    }

    void _InsertFront(Index idx) noexcept
    {
        Node& n = m_Nodes[idx];

        n.prev = NULL_INDEX;
        n.next = m_Head;

        if (m_Head != NULL_INDEX)
            m_Nodes[m_Head].prev = idx;

        m_Head = idx;

        if (m_Tail == NULL_INDEX)
            m_Tail = idx;
    }

    void _RemoveNode(Index idx) noexcept
    {
        Node& n = m_Nodes[idx];

        if (n.prev != NULL_INDEX)
            m_Nodes[n.prev].next = n.next;
        else
            m_Head = n.next;

        if (n.next != NULL_INDEX)
            m_Nodes[n.next].prev = n.prev;
        else
            m_Tail = n.prev;

        n.prev = NULL_INDEX;
        n.next = NULL_INDEX;
    }

    void _MoveToFront(Index idx) noexcept
    {
        if (idx == m_Head)
            return;

        _RemoveNode(idx);
        _InsertFront(idx);
    }
};

template<typename ObjectID>
class FIFOPolicy
{
    static_assert(std::is_trivially_copyable_v<ObjectID>);
    static_assert(std::atomic<ObjectID>::is_always_lock_free);
    static_assert(std::atomic<std::uint64_t>::is_always_lock_free);

    static constexpr std::uint64_t kEmpty = 0;
    static constexpr std::uint64_t kBusy  = UINT64_MAX;

    struct Slot
    {
        std::atomic<std::uint64_t> stamp{ kEmpty };
        std::atomic<ObjectID> id{};
    };

public:
    struct Handle
    {
        ObjectID id{};
        std::uint64_t index{};
        std::uint64_t stamp{ kEmpty };
    };

    explicit FIFOPolicy(std::size_t capacity) : m_Slots(capacity) {}

    bool Create()
    {
        return true;
    }

    void Resize(std::size_t capacity) { m_Slots = std::vector<Slot>(capacity); }

    void OnAccess(Handle&) noexcept
    {
        // FIFO ignores accesses
    }

    Handle OnInsert(ObjectID id) noexcept
    {
        for (std::size_t i = 0; i < m_Slots.size(); ++i)
        {
            Slot& slot = m_Slots[i];
            std::uint64_t expected = kEmpty;

            if (!slot.stamp.compare_exchange_strong(
                    expected, kBusy, std::memory_order_acquire,
                    std::memory_order_relaxed))
                continue;

            const auto stamp =
                m_NextStamp.fetch_add(1, std::memory_order_relaxed);
            slot.id.store(id, std::memory_order_release);
            slot.stamp.store(stamp, std::memory_order_release);
            return Handle{ id, i, stamp };
        }
        return Handle{}; // no free slot seen
    }

    void OnRemove(Handle& handle) noexcept
    {
        if (handle.stamp == kEmpty) return;

        // A stale handle fails here, so it can't remove a newer entry
        std::uint64_t expected = handle.stamp;
        m_Slots[handle.index].stamp.compare_exchange_strong(
            expected, kEmpty, std::memory_order_release,
            std::memory_order_relaxed);
        handle.stamp = kEmpty;
    }

    ObjectID SelectVictim() noexcept
    {
        while (true)
        {
            Slot* oldest = nullptr;
            std::uint64_t best = kBusy;

            for (Slot& slot : m_Slots)
            {
                const auto s = slot.stamp.load(std::memory_order_acquire);
                if (s != kEmpty && s < best)
                {
                    best = s;
                    oldest = &slot;
                }
            }

            if (!oldest) return 0;

            const ObjectID id = oldest->id.load(std::memory_order_acquire);

            // Stamps are never reused, so success means id matches best
            if (oldest->stamp.compare_exchange_strong(
                    best, kEmpty, std::memory_order_acq_rel,
                    std::memory_order_relaxed))
                return id;
        }
    }

    void BindBuffers(GLint)
    {
        // no-op
    }

private:
    std::vector<Slot> m_Slots;
    std::atomic<std::uint64_t> m_NextStamp{ 1 };
};

#endif