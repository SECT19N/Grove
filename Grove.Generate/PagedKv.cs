namespace Grove.Generate;

public static class PagedKv {
    /// <summary>A page table maps each sequence's logical pages to physical ones.</summary>
    public static (int Page, int Slot) Address(int[] pageTable, int tokenPosition, int pageSize)
        => (pageTable[tokenPosition / pageSize], tokenPosition % pageSize);
}
